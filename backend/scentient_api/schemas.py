from typing import Literal

from pydantic import BaseModel, Field, field_validator

Audience = Literal["women", "men", "unisex"]


class Notes(BaseModel):
    top: list[str]
    middle: list[str]
    base: list[str]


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


class ClassProbability(BaseModel):
    family: str
    probability: float


class PredictResponse(BaseModel):
    smiles: str
    family: str = Field(description="Most likely odor family")
    probabilities: list[ClassProbability] = Field(description="All families, highest first")
    in_training_set: str | None = Field(description="Name of the training molecule if this structure is one")


class ClassMetric(BaseModel):
    f1: float
    support: int


class Artifact(BaseModel):
    sha256: str = Field(description="Combined hash of the model artifacts")
    files: dict[str, str]
    trained_at: str | None


class ModelMetrics(BaseModel):
    trained_at: str
    classifier: str
    n_estimators: int
    n_molecules: int
    n_features: int
    n_classes: int
    cv_folds: int
    cv_accuracy: float
    chance_accuracy: float
    per_class: dict[str, ClassMetric]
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
