"""Shared structure-identifier helpers (InChI input, InChI/InChIKey output) used by both predict pages."""
import numpy as np
import pandas as pd
from rdkit import Chem


def structure_to_smiles(structure):
    """Return a SMILES for a user-supplied structure string.

    Strings starting with ``InChI=`` are converted with RDKit (stereochemistry kept); anything else is
    returned unchanged (stripped). Unconvertible InChI strings are returned unchanged so that they are
    flagged as invalid downstream.
    """
    if not isinstance(structure, str):
        return structure
    structure = structure.strip()
    if structure.upper().startswith("INCHI="):
        try:
            mol = Chem.MolFromInchi(structure)
            if mol is not None:
                return Chem.MolToSmiles(mol)
        except Exception:
            pass
    return structure


def smiles_to_inchi(smiles):
    """InChI string for a SMILES via RDKit, or NaN if it cannot be parsed/converted."""
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        return Chem.MolToInchi(mol) if mol is not None else np.nan
    except Exception:
        return np.nan


def inchi_to_inchikey(inchi):
    return Chem.InchiToInchiKey(inchi) if isinstance(inchi, str) else np.nan


def normalise_structure_column(df: pd.DataFrame) -> pd.DataFrame:
    """Convert InChI inputs in ``df['SMILES']`` to SMILES (in place) and add ``InChI``/``InChIKey`` columns.

    If any input was converted, the original strings are kept in an ``Input`` column at the front.
    """
    original = df["SMILES"].tolist()
    df["SMILES"] = [structure_to_smiles(x) for x in original]
    if any(isinstance(a, str) and a.strip() != b for a, b in zip(original, df["SMILES"])):
        df.insert(0, "Input", original)
    inchi = df["SMILES"].apply(smiles_to_inchi)
    pos = df.columns.get_loc("SMILES") + 1
    df.insert(pos, "InChI", inchi)
    df.insert(pos + 1, "InChIKey", inchi.apply(inchi_to_inchikey))
    return df
