import logging
import os
from functools import lru_cache

import joblib
import pandas as pd
from rdkit import Chem

from featurize import featurize_mol
from paths import MODEL_PKL

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


@lru_cache(maxsize=2)
def _load_model(path, stamp):
    # `stamp` is the file's mtime, so a retrain invalidates the cache.
    import train_model  # noqa: F401  (defines OdorModel, needed to unpickle)
    return joblib.load(path)


def load_model(path=MODEL_PKL):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No trained model at {path}. Run `python src/main.py --train` first.")
    return _load_model(path, os.path.getmtime(path))


def predict_smiles_proba(smiles, model_path=MODEL_PKL):
    """Probability of each odor descriptor for a SMILES string, highest first."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
    model = load_model(model_path)
    proba = model.predict_proba(featurize_mol(mol))[0]
    return pd.Series(proba, index=model.labels).sort_values(ascending=False)


def predict_smiles(smiles, k=3, model_path=MODEL_PKL):
    return predict_smiles_proba(smiles, model_path).index[:k].tolist()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(predict_smiles_proba(sys.argv[1]).head(5).round(2).to_string())
    else:
        print("Usage: python predict.py <SMILES>")
