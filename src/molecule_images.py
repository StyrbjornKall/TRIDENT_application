"""2D structure rendering for the prediction pages, in the ``prettymolecule`` style."""
from typing import Optional

import streamlit as st
from prettymolecule import molecule_from_smiles, render_svg

BALL_SIZE = 0.7


@st.cache_data(show_spinner=False, max_entries=256)
def smiles_to_svg(smiles: str, width: int = 500, height: int = 400) -> Optional[str]:
    """Flat 2D SVG of a SMILES (transparent background), or ``None`` if it cannot be drawn."""
    if not smiles or "*" in smiles:
        return None
    try:
        mol = molecule_from_smiles(smiles, flat=True)
        return render_svg(mol, width=width, height=height, flat=True, ball_size=BALL_SIZE)
    except Exception:
        return None


def show_structure(smiles: str) -> None:
    """Show one structure, or a 'not chemically valid' error."""
    svg = smiles_to_svg(smiles)
    if svg is None:
        st.error("Not chemically valid", icon=":material/error:")
    else:
        st.image(svg, caption=smiles)


def show_structures(smiles_list: list, n_cols: int = 3) -> None:
    """Show structures in a grid; invalid ones get an error in their cell."""
    for start in range(0, len(smiles_list), n_cols):
        cols = st.columns(n_cols)
        for col, smi in zip(cols, smiles_list[start:start + n_cols]):
            with col:
                show_structure(str(smi))
