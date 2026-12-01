"""FastAPI app factory. Heavy objects (catalogue, TF-IDF index, dupe finder, model) load once in `lifespan`."""

import logging
import math
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from . import __version__
from .cache import LRUCache
from .config import Settings
from .db import Perfume, catalogue_frame, make_engine, make_session_factory
from .ml import Catalogue, Predictor, import_src, model_card, to_list
from .observability import REQUEST_ID_HEADER, RequestContextMiddleware, RequestStats, configure_logging
from .schemas import (
    Alternative,
    AlternativesResponse,
    Audience,
    DescriptorProbability,
    Health,
    MatchHit,
    ModelMetrics,
    Notes,
    PerfumeOut,
    PerfumePage,
    PredictRequest,
    PredictResponse,
    Price,
    PriceTier,
    SearchHit,
    SearchResponse,
    ServiceMetrics,
)

log = logging.getLogger("scentient.api")


@dataclass
class AppState:
    settings: Settings
    sessions: sessionmaker[Session]
    catalogue: Catalogue
    predictor: Predictor
    model: dict[str, object]
    perfumes: dict[int, PerfumeOut]
    search_cache: LRUCache
    predict_cache: LRUCache
    alternatives_cache: LRUCache
    stats: RequestStats
    startup_seconds: float


def display(slug: object) -> str:
    return str(slug).replace("-", " ").title()


def is_clone_house(brand_slug: str) -> bool:
    from dupe_finder import is_clone_house as src_is_clone_house  # src/ is importable once the app starts

    return bool(src_is_clone_house(brand_slug))


def price_of(usd: object, tier: object) -> Price | None:
    if usd is None or not isinstance(tier, str) or (isinstance(usd, float) and math.isnan(usd)):
        return None
    return Price(usd_per_100ml=float(usd), tier=tier)  # type: ignore[arg-type]


def perfume_from_row(r: Perfume) -> PerfumeOut:
    return PerfumeOut(
        id=r.id,
        name=display(r.slug),
        slug=r.slug,
        brand=display(r.brand),
        brand_slug=r.brand,
        url=r.url,
        gender=r.gender,
        rating_value=r.rating_value,
        rating_count=r.rating_count,
        year=r.year,
        notes=Notes(top=to_list(r.top_notes), middle=to_list(r.middle_notes), base=to_list(r.base_notes)),
        accords=[a for a in (r.accord1, r.accord2, r.accord3, r.accord4, r.accord5) if a],
        price=price_of(r.usd_per_100ml, r.price_tier),
    )


def perfumes_from_frame(catalogue: Catalogue) -> dict[int, PerfumeOut]:
    out = {}
    for row in catalogue.frame.to_dict("records"):
        year = row["Year"]
        out[int(row["id"])] = PerfumeOut(
            id=int(row["id"]),
            name=display(row["Perfume"]),
            slug=row["Perfume"],
            brand=display(row["Brand"]),
            brand_slug=row["Brand"],
            url=row["url"],
            gender=row["Gender"],
            rating_value=float(row["Rating Value"]),
            rating_count=int(row["Rating Count"]),
            year=None if year is None or (isinstance(year, float) and math.isnan(year)) else int(year),
            notes=Notes(top=to_list(row["Top"]), middle=to_list(row["Middle"]), base=to_list(row["Base"])),
            accords=[a for a in (row[f"mainaccord{i}"] for i in range(1, 6)) if isinstance(a, str) and a],
            price=price_of(row["usd_per_100ml"], row["tier"]),
        )
    return out


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)
    stats = RequestStats()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        t0 = time.perf_counter()
        import_src(settings.src_dir)
        engine = make_engine(settings.database_url, settings.db_pool_size)
        sessions = make_session_factory(engine)
        with sessions() as s:
            frame = catalogue_frame(s)
        catalogue = Catalogue(frame)
        predictor = Predictor(settings.models_dir, settings.odor_csv)
        app.state.ctx = AppState(
            settings=settings,
            sessions=sessions,
            catalogue=catalogue,
            predictor=predictor,
            model=model_card(settings.models_dir),
            perfumes=perfumes_from_frame(catalogue),
            search_cache=LRUCache(settings.cache_size, settings.cache_enabled),
            predict_cache=LRUCache(settings.cache_size, settings.cache_enabled),
            alternatives_cache=LRUCache(settings.cache_size, settings.cache_enabled),
            stats=stats,
            startup_seconds=round(time.perf_counter() - t0, 2),
        )
        log.info(
            "startup complete",
            extra={
                "fields": {
                    "startup_seconds": app.state.ctx.startup_seconds,
                    "perfumes": len(catalogue),
                    "cache_enabled": settings.cache_enabled,
                }
            },
        )
        yield
        engine.dispose()

    app = FastAPI(
        title="SCENTIENT API",
        version=__version__,
        lifespan=lifespan,
        description="Perfume catalogue, note search, dupe finding and odor prediction from molecular structure.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestContextMiddleware, stats=stats)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", extra={"fields": {"request_id": getattr(request.state, "request_id", None)}})
        return JSONResponse(
            {"detail": "internal error", "request_id": getattr(request.state, "request_id", None)}, status_code=500
        )

    def ctx(request: Request) -> AppState:
        state: AppState = request.app.state.ctx
        return state

    Ctx = Annotated[AppState, Depends(ctx)]

    @app.get("/health", response_model=Health, tags=["service"])
    def health(c: Ctx) -> Health:
        return Health(
            status="ok",
            version=__version__,
            catalogue_size=len(c.catalogue),
            model_loaded=True,
            startup_seconds=c.startup_seconds,
        )

    @app.get("/metrics", response_model=ServiceMetrics, tags=["service"])
    def metrics(c: Ctx) -> ServiceMetrics:
        caches = {
            "search": c.search_cache.stats(),
            "alternatives": c.alternatives_cache.stats(),
            "predict": c.predict_cache.stats(),
        }
        return ServiceMetrics.model_validate({**c.stats.snapshot(), "caches": caches})

    @app.get("/perfumes", response_model=PerfumePage, tags=["catalogue"])
    def list_perfumes(
        c: Ctx,
        note: Annotated[str | None, Query(max_length=60, description="Substring of any note")] = None,
        house: Annotated[str | None, Query(max_length=60, description="Substring of the house name")] = None,
        min_rating: Annotated[float, Query(ge=0, le=5)] = 0.0,
        min_ratings: Annotated[int, Query(ge=0, description="Minimum number of ratings")] = 0,
        audience: Audience | None = None,
        tier: Annotated[list[PriceTier] | None, Query(description="Price tiers to include (repeatable)")] = None,
        max_price: Annotated[float | None, Query(gt=0, description="Max estimated USD per 100 ml")] = None,
        sort: Literal["most_rated", "highest_rated", "newest", "cheapest"] = "most_rated",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> PerfumePage:
        conds = [Perfume.rating_value >= min_rating, Perfume.rating_count >= min_ratings]
        if note:
            conds.append(Perfume.notes_all.ilike(f"%{note.strip().lower()}%"))
        if house:
            conds.append(Perfume.brand_search.ilike(f"%{house.strip().lower().replace('-', ' ')}%"))
        if audience:
            conds.append(Perfume.gender == audience)
        if tier:
            conds.append(Perfume.price_tier.in_(tier))
        if max_price is not None:
            conds.append(Perfume.usd_per_100ml <= max_price)
        orders: dict[str, list[Any]] = {
            "most_rated": [Perfume.rating_count.desc(), Perfume.id],
            "highest_rated": [Perfume.rating_value.desc(), Perfume.rating_count.desc(), Perfume.id],
            "newest": [Perfume.year.desc().nulls_last(), Perfume.rating_count.desc(), Perfume.id],
            "cheapest": [Perfume.usd_per_100ml.asc().nulls_last(), Perfume.rating_count.desc(), Perfume.id],
        }
        order = orders[sort]
        with c.sessions() as s:
            total = s.scalar(select(func.count()).select_from(Perfume).where(*conds)) or 0
            rows = s.scalars(
                select(Perfume).where(*conds).order_by(*order).offset((page - 1) * page_size).limit(page_size)
            ).all()
        return PerfumePage(
            items=[perfume_from_row(r) for r in rows],
            total=total,
            page=page,
            page_size=page_size,
            pages=max(1, math.ceil(total / page_size)),
        )

    @app.get("/perfumes/match", response_model=list[MatchHit], tags=["catalogue"])
    def match_perfume(
        c: Ctx, q: Annotated[str, Query(min_length=1, max_length=100)], limit: Annotated[int, Query(ge=1, le=20)] = 8
    ) -> list[MatchHit]:
        """Resolve a typed name ('dior savage', 'br540') to catalogue entries, best first."""
        hits = c.catalogue.match(q, limit)
        out = []
        for pid, score in hits:
            p = c.perfumes[pid]
            label = f"{p.name} by {p.brand}" + (f" ({p.year}, {p.gender})" if p.year else f" ({p.gender})")
            out.append(MatchHit(id=pid, label=label, score=round(score, 1)))
        return out

    @app.get(
        "/perfumes/{perfume_id}",
        response_model=PerfumeOut,
        tags=["catalogue"],
        responses={404: {"description": "No such perfume"}},
    )
    def get_perfume(c: Ctx, perfume_id: int) -> PerfumeOut:
        with c.sessions() as s:
            row = s.get(Perfume, perfume_id)
        if row is None:
            raise HTTPException(404, "perfume not found")
        return perfume_from_row(row)

    @app.get("/search", response_model=SearchResponse, tags=["search"])
    def search(
        c: Ctx,
        notes: Annotated[
            str, Query(min_length=1, max_length=200, description="Notes and accords, e.g. 'vanilla tonka'")
        ],
        audience: Audience | None = None,
        min_ratings: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=50)] = 20,
    ) -> SearchResponse:
        key = (" ".join(notes.lower().split()), audience, min_ratings, limit)
        hits = c.search_cache.get_or_compute(key, lambda: c.catalogue.search(key[0], limit, audience, min_ratings))
        return SearchResponse(
            query=notes, results=[SearchHit(perfume=c.perfumes[i], score=round(s, 4)) for i, s in hits]
        )

    @app.get(
        "/perfumes/{perfume_id}/alternatives",
        response_model=AlternativesResponse,
        tags=["search"],
        responses={404: {"description": "No such perfume"}},
    )
    def alternatives(
        c: Ctx,
        perfume_id: int,
        limit: Annotated[int, Query(ge=1, le=50)] = 12,
        clones_only: bool = False,
        hide_same_house: bool = True,
        cheaper_only: Annotated[bool, Query(description="Only houses with a lower estimated price")] = False,
        max_price: Annotated[float | None, Query(gt=0, description="Max estimated USD per 100 ml")] = None,
        min_ratings: Annotated[int, Query(ge=0)] = 10,
    ) -> AlternativesResponse:
        if perfume_id not in c.catalogue.pos_by_id:
            raise HTTPException(404, "perfume not found")
        ranked = c.alternatives_cache.get_or_compute(perfume_id, lambda: c.catalogue.alternatives(perfume_id))
        base = c.perfumes[perfume_id]
        base_notes = {n.lower() for n in base.notes.top + base.notes.middle + base.notes.base}
        base_usd = base.price.usd_per_100ml if base.price else None
        results = []
        for pid, sim in zip(ranked["id"].to_numpy(), ranked["similarity"].to_numpy(), strict=True):
            p = c.perfumes[int(pid)]
            if p.rating_count < min_ratings or (hide_same_house and p.brand_slug == base.brand_slug):
                continue
            if clones_only and not is_clone_house(p.brand_slug):
                continue
            usd = p.price.usd_per_100ml if p.price else None
            if cheaper_only and (usd is None or base_usd is None or usd >= base_usd):
                continue
            if max_price is not None and (usd is None or usd > max_price):
                continue
            shared = sorted({n.lower() for n in p.notes.top + p.notes.middle + p.notes.base} & base_notes)
            saving = round(base_usd - usd, 2) if usd is not None and base_usd is not None and usd < base_usd else None
            results.append(
                Alternative(perfume=p, similarity=float(np.round(sim, 2)), shared_notes=shared, saving_usd=saving)
            )
            if len(results) == limit:
                break
        return AlternativesResponse(base=base, results=results)

    @app.post(
        "/predict",
        response_model=PredictResponse,
        tags=["odor model"],
        responses={422: {"description": "SMILES missing or not parseable"}},
    )
    def predict(c: Ctx, body: PredictRequest) -> PredictResponse:
        try:
            # Same molecule, same answer: key on canonical SMILES so "OCC" and "CCO" share an entry.
            key = c.predictor.canonical(body.smiles)
            proba = c.predict_cache.get_or_compute(key, lambda: c.predictor.predict(body.smiles))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        top = proba.head(15)
        return PredictResponse(
            smiles=body.smiles,
            top_descriptors=[str(k) for k in top.index[:3]],
            descriptors=[
                DescriptorProbability(
                    descriptor=str(k), probability=round(float(v), 4), typical=c.predictor.prevalence.get(str(k), 0.0)
                )
                for k, v in top.items()
            ],
            known_descriptors=c.predictor.known_descriptors(body.smiles),
        )

    @app.get("/model/metrics", response_model=ModelMetrics, tags=["odor model"])
    def get_model_metrics(c: Ctx) -> ModelMetrics:
        return ModelMetrics.model_validate(c.model)

    return app
