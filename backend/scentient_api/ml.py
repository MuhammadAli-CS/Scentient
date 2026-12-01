"""Thin wrappers that load the existing ML code in src/ once and serve it per request.

Nothing here retrains or changes a model; it only imports src/ and keeps the
loaded objects in memory.
"""

import hashlib
import json
import logging
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger("scentient.ml")


def import_src(src_dir: Path) -> None:
    """src/ uses flat imports (`from paths import ...`), so it goes on sys.path once."""
    path = str(src_dir)
    if path not in sys.path:
        sys.path.insert(0, path)


class Catalogue:
    """The perfume catalogue in memory, plus the TF-IDF index and dupe finder built from it."""

    def __init__(self, frame: pd.DataFrame) -> None:
        from dupe_finder import DupeFinder
        from search_index import SearchIndex

        self.frame = frame.reset_index(drop=True)
        self.ids = self.frame["id"].to_numpy()
        self.pos_by_id = {int(i): p for p, i in enumerate(self.ids)}
        self.search_index = SearchIndex(self.frame)
        self.finder = DupeFinder(df=self.frame)
        self.gender = self.frame["Gender"].str.lower().to_numpy()
        self.rating_count = self.frame["Rating Count"].to_numpy()

    def __len__(self) -> int:
        return len(self.frame)

    def search(self, query: str, limit: int, audience: str | None, min_ratings: int) -> list[tuple[int, float]]:
        mask = self.rating_count >= min_ratings
        if audience:
            mask &= self.gender == audience
        idx, scores = self.search_index.top(query, k=limit, mask=mask)
        return [(int(self.ids[i]), float(s)) for i, s in zip(idx, scores, strict=True)]

    def match(self, query: str, limit: int) -> list[tuple[int, float]]:
        return [(int(self.ids[p]), score) for p, score in self.finder.search(query, limit=limit)]

    def alternatives(self, perfume_id: int, pool: int = 300) -> pd.DataFrame:
        """Dupe-finder ranking for one perfume (similarity in %), with catalogue ids attached."""
        pos = self.pos_by_id[perfume_id]
        res = self.finder.find_dupes(base_idx=pos, top_n=pool)
        if res is None or res.empty:
            return pd.DataFrame(columns=["id", "similarity"])
        res = res.assign(id=self.ids[res["index"].to_numpy()], similarity=res["Similarity (%)"])
        return res


class Predictor:
    """The random-forest odor classifier from src/predict.py, loaded once."""

    def __init__(self, models_dir: Path, training_smiles_csv: Path | None = None) -> None:
        from predict import load_artifacts, predict_smiles_proba

        self.models_dir = models_dir
        load_artifacts(str(models_dir))  # unpickle scaler, model, encoder now
        self._predict: Callable[..., pd.Series] = predict_smiles_proba
        self._lock = threading.Lock()  # Mordred's calculator isn't documented as thread-safe
        self.predict("CCO")  # builds the Mordred calculator (slow) before traffic
        self.training_set: dict[str, str] = {}
        if training_smiles_csv and training_smiles_csv.exists():
            from rdkit import Chem

            for name, smi in pd.read_csv(training_smiles_csv)[["name", "smiles"]].itertuples(index=False):
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    self.training_set[Chem.MolToSmiles(mol)] = name

    def predict(self, smiles: str) -> pd.Series:
        with self._lock:
            return self._predict(smiles, models_dir=str(self.models_dir))

    @staticmethod
    def canonical(smiles: str) -> str:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smiles}")
        return str(Chem.MolToSmiles(mol))

    def training_name(self, smiles: str) -> str | None:
        try:
            return self.training_set.get(self.canonical(smiles))
        except ValueError:
            return None


ARTIFACT_FILES = ["odor_model.pkl", "scaler.pkl", "label_encoder.pkl", "clean_columns.json", "top_features.json"]


def model_card(models_dir: Path) -> dict[str, Any]:
    """metrics.json plus a content hash of the artifacts, so a served model is identifiable."""
    metrics = json.loads((models_dir / "metrics.json").read_text())
    digest = hashlib.sha256()
    files = {}
    for name in ARTIFACT_FILES:
        data = (models_dir / name).read_bytes()
        digest.update(name.encode() + data)
        files[name] = hashlib.sha256(data).hexdigest()[:12]
    metrics["artifact"] = {"sha256": digest.hexdigest()[:16], "files": files, "trained_at": metrics.get("trained_at")}
    return metrics


def to_list(v: object) -> list[str]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    return [n.strip() for n in str(v).split(",") if n.strip()]


def json_default(o: object) -> object:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))


__all__ = ["Catalogue", "Predictor", "import_src", "model_card", "to_list", "json_default"]
log.debug("ml module loaded")
