"""Repository-relative paths so the app and CLI work from any working directory."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")

# Odor model
ODOR_CSV = os.path.join(DATA_DIR, "odor_molecules.csv")        # SMILES + 138 descriptor labels
FEATURES_CSV = os.path.join(DATA_DIR, "mordred_features.csv.gz")  # cached Mordred descriptors, keyed by SMILES
IMPORTANCE_CSV = os.path.join(DATA_DIR, "feature_importance.csv")
MODEL_PKL = os.path.join(MODELS_DIR, "odor_model.pkl")
METRICS_JSON = os.path.join(MODELS_DIR, "metrics.json")

# Perfume catalogue
PERFUMES_CSV = os.path.join(DATA_DIR, "perfumes.csv")
BRAND_PRICES_CSV = os.path.join(DATA_DIR, "brand_prices.csv")
