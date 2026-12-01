"""End-to-end training: SMILES -> Mordred descriptors (cached) -> multi-label odor model."""
import logging
import os

import pandas as pd

from paths import FEATURES_CSV, MODELS_DIR, ODOR_CSV

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def load_odor_data():
    df = pd.read_csv(ODOR_CSV)
    labels = df.columns[2:].tolist()   # nonStereoSMILES, descriptors, then one 0/1 column per label
    return df, labels


def run_train_pipeline(progress=None):
    """`progress(message)` is called before each stage."""
    from featurize import featurize_smiles
    from train_model import train_model

    def report(msg):
        logging.info(msg)
        if progress:
            progress(msg)

    os.makedirs(MODELS_DIR, exist_ok=True)
    df, labels = load_odor_data()
    report(f"Loading descriptors for {len(df):,} molecules (computing any that aren't cached)")
    X = featurize_smiles(df["nonStereoSMILES"].tolist(), cache_csv=FEATURES_CSV)
    return train_model(X, df[labels].to_numpy(), labels, progress=report)


if __name__ == "__main__":
    run_train_pipeline()
