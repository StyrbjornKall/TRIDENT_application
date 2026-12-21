"""2D structure rendering for the prediction pages, using RDKit."""
from typing import Optional

import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

_transparent_draw_options = rdMolDraw2D.MolDrawOptions()
_transparent_draw_options.clearBackground = False


@st.cache_data(show_spinner=False, max_entries=256)
def smiles_to_png(smiles: str) -> Optional[bytes]:
    """PNG (transparent background, SMILES as legend) of a SMILES, or ``None`` if it cannot be drawn."""
    if not smiles or "*" in smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Draw.MolsToGridImage([mol], legends=[smiles], drawOptions=_transparent_draw_options, returnPNG=True)
    except Exception:
        return None


def show_structure(smiles: str) -> None:
    """Show one structure, or a 'not chemically valid' error."""
    img = smiles_to_png(smiles)
    if img is None:
        st.error("Not chemically valid", icon=":material/error:")
    else:
        st.image(img)


def show_structures(smiles_list: list, n_cols: int = 3) -> None:
    """Show structures in a grid; invalid ones get an error in their cell."""
    for start in range(0, len(smiles_list), n_cols):
        cols = st.columns(n_cols)
        for col, smi in zip(cols, smiles_list[start:start + n_cols]):
            with col:
                show_structure(str(smi))
