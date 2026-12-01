"""The fast inference path must give the same numbers as the original pandas/sklearn path."""

import numpy as np
import pandas as pd

from scentient_api.config import REPO_ROOT


def test_fast_inference_matches_original() -> None:
    from predict import load_model

    model = load_model(str(REPO_ROOT / "models" / "odor_model.pkl"))
    X = pd.read_csv(REPO_ROOT / "data" / "mordred_features.csv.gz", nrows=200).set_index("smiles")

    # Original preprocessing: label-aligned pandas ops + StandardScaler.transform
    Z_ref = model.scaler.transform(
        X.reindex(columns=model.columns).replace([np.inf, -np.inf], np.nan).fillna(0).clip(model.lo, model.hi, axis=1)
    )
    np.testing.assert_allclose(model.transform(X), Z_ref, rtol=0, atol=1e-12)

    # Original one-vs-rest logistic regression (a loop over 138 sklearn estimators)
    np.testing.assert_allclose(model._lr_proba(Z_ref), model.lr.predict_proba(Z_ref), rtol=0, atol=1e-12)

    p_ref = 0.5 * model.lr.predict_proba(Z_ref) + 0.5 * np.mean(
        [m.predict_proba(Z_ref.astype(np.float32)) for m in model.mlps], axis=0
    )
    p = model.predict_proba(X)
    np.testing.assert_allclose(p, p_ref, rtol=0, atol=1e-9)
    assert (np.argsort(-p, axis=1) == np.argsort(-p_ref, axis=1)).all()
