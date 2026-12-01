import logging
import os

import pandas as pd
from mordred import Calculator, descriptors
from rdkit import Chem

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

_CALC = None


def get_calculator():
    """Build the 2D Mordred calculator once; construction is slow."""
    global _CALC
    if _CALC is None:
        _CALC = Calculator(descriptors, ignore_3D=True)
    return _CALC


def featurize_smiles(smiles_list, cache_csv=None, nproc=None):
    """Mordred descriptors for each SMILES, reusing rows already in `cache_csv`.

    Descriptors that fail for a molecule come back as NaN. Returns a DataFrame
    indexed by SMILES in the order given.
    """
    cached = None
    if cache_csv and os.path.exists(cache_csv):
        cached = pd.read_csv(cache_csv).drop_duplicates("smiles").set_index("smiles")
    todo = [s for s in dict.fromkeys(smiles_list) if cached is None or s not in cached.index]
    if todo:
        logging.info(f"Computing Mordred descriptors for {len(todo)} molecules")
        mols = [Chem.MolFromSmiles(s) for s in todo]
        bad = [s for s, m in zip(todo, mols) if m is None]
        if bad:
            raise ValueError(f"Invalid SMILES: {bad[:5]}")
        new = get_calculator().pandas(mols, nproc=nproc or os.cpu_count(), quiet=True)
        new = new.apply(pd.to_numeric, errors="coerce").astype("float32")
        new.index = todo
        new.index.name = "smiles"
        cached = new if cached is None else pd.concat([cached, new])
        if cache_csv:
            cached.reset_index().to_csv(cache_csv, index=False, float_format="%.6g")
            logging.info(f"Descriptor cache now holds {len(cached)} molecules")
    else:
        logging.info("All descriptors found in cache")
    return cached.loc[list(smiles_list)]


def featurize_mol(mol):
    """Descriptors for one RDKit molecule, as a one-row DataFrame."""
    return pd.DataFrame([get_calculator()(mol).asdict()]).apply(pd.to_numeric, errors="coerce")
