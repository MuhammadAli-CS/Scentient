from typing import Literal

from pydantic import BaseModel, Field, field_validator

Audience = Literal["women", "men", "unisex"]
PriceTier = Literal["Budget", "Mid-range", "Designer", "Niche", "Luxury niche"]


class Notes(BaseModel):
    top: list[str]
    middle: list[str]
    base: list[str]


class Price(BaseModel):
    usd_per_100ml: float = Field(description="Typical retail price per 100 ml for the house (an estimate)")
    tier: PriceTier


class PerfumeOut(BaseModel):
    id: int
    name: str = Field(description="Display name, e.g. 'Baccarat Rouge 540'")
    slug: str
    brand: str = Field(description="Display name of the house")
    brand_slug: str
    url: str = Field(description="Fragrantica page")
    gender: str
    rating_value: float
    rating_count: int
    year: int | None
    notes: Notes
    accords: list[str]
    price: Price | None = Field(description="House-level estimate; null for houses without one")


class PerfumePage(BaseModel):
    items: list[PerfumeOut]
    total: int
    page: int
    page_size: int
    pages: int


class SearchHit(BaseModel):
    perfume: PerfumeOut
    score: float = Field(description="Cosine similarity of TF-IDF vectors, 0 to 1")


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]


class Alternative(BaseModel):
    perfume: PerfumeOut
    similarity: float = Field(description="Dupe-finder similarity in percent, capped at 100")
    shared_notes: list[str]
    saving_usd: float | None = Field(description="Estimated price difference per 100 ml when cheaper than the base")


class AlternativesResponse(BaseModel):
    base: PerfumeOut
    results: list[Alternative]


class MatchHit(BaseModel):
    id: int
    label: str
    score: float


class PredictRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=500, examples=["COc1cc(C=O)ccc1O"])

    @field_validator("smiles")
    @classmethod
    def must_parse(cls, v: str) -> str:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]  # keep RDKit's parse errors out of the logs
        v = v.strip()
        if not v or Chem.MolFromSmiles(v) is None:
            raise ValueError("not a valid SMILES string")
        return v


class DescriptorProbability(BaseModel):
    descriptor: str
    probability: float
    typical: float = Field(description="Share of training molecules with this descriptor (the base rate)")


class PredictResponse(BaseModel):
    smiles: str
    top_descriptors: list[str] = Field(description="The three most likely odor descriptors")
    descriptors: list[DescriptorProbability] = Field(description="The 15 most likely descriptors, highest first")
    known_descriptors: list[str] | None = Field(
        description="True descriptors if this molecule is in the training data, so the prediction isn't a fair test"
    )


class LabelMetric(BaseModel):
    auc: float
    molecules: int


class Artifact(BaseModel):
    sha256: str = Field(description="Combined hash of the model artifacts")
    files: dict[str, str]
    trained_at: str | None


class ModelMetrics(BaseModel):
    trained_at: str
    model: str
    n_molecules: int
    n_features: int
    n_labels: int
    cv_folds: int
    macro_auc: float = Field(description="Mean ROC AUC over all descriptors, out of fold")
    top3_hit_rate: float = Field(description="Share of molecules where a top-3 prediction is a true descriptor")
    top3_hit_rate_baseline: float = Field(description="Same, always guessing the three most common descriptors")
    per_label: dict[str, LabelMetric]
    artifact: Artifact


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    catalogue_size: int
    model_loaded: bool
    startup_seconds: float


class ServiceMetrics(BaseModel):
    uptime_s: float
    requests_total: int
    responses_by_class: dict[str, int]
    error_rate_5xx: float
    caches: dict[str, dict[str, int | bool]]
