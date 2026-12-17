"""Prediction-reliability layer for the TRIDENT-2 page (app-owned).

Wraps the ``trident_2_reliability`` package: loads the (cached) service once, assesses a
batch of queries from the model's CLS embeddings, and flattens the resulting card payloads
into DataFrame columns.

Reliability depends only on (canonical SMILES, effect, species): route/lifestage/unit/duration
influence the embedding but not the lookup. The package must not give an estimate for species
without training data, so those get "Not available".

The package version (pinned in ``pyproject.toml``) and the index it downloads belong to the
final model ``cn510alz`` epoch 70; bump them together with the model.
"""
from __future__ import annotations

import io
import os
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from loguru import logger

try:  # the app keeps working (without reliability) if the package or its data are missing
    from trident_2_reliability import (
        ENDPOINTS,
        NO_ESTIMATE,
        ReliabilityService,
        __version__ as RELIABILITY_VERSION,
        render_card_html,
    )
    from trident_2_reliability.card import BADGE_COLORS
except Exception as exc:  # pragma: no cover
    logger.warning(f"trident_2_reliability unavailable: {exc}")
    ReliabilityService = None
    RELIABILITY_VERSION = None
    BADGE_COLORS = {}
    ENDPOINTS = ("EC50", "EC10", "NOEC", "LOEC")
    NO_ESTIMATE = "No estimate"

    def render_card_html(payload):  # type: ignore[misc]
        return ""

NOT_AVAILABLE = "Not available"
INVALID_SMILES = "Invalid SMILES"
NOT_AVAILABLE_COLOR = "#6b7280"

# Optional override of the data folder; else the package cache / TRIDENT_2_RELIABILITY_DATA.
RELIABILITY_DATA_DIR = os.environ.get("TRIDENT2_RELIABILITY_DIR") or None


@st.cache_resource(show_spinner="Loading prediction-reliability index into memory (this can take a moment)...")
def load_reliability_service() -> Optional["ReliabilityService"]:
    """Load the reliability service once; ``None`` if unavailable (reliability is then skipped)."""
    if ReliabilityService is None:
        return None
    try:
        return ReliabilityService.load(RELIABILITY_DATA_DIR)
    except Exception as exc:
        logger.error(f"Could not load reliability service: {exc}")
        return None


def badge_columns() -> list[str]:
    return [f"{ep} reliability" for ep in ENDPOINTS]


def _detail_columns() -> list[str]:
    cols = []
    for ep in ENDPOINTS:
        cols += [
            f"{ep} reliability score",
            f"{ep} reliability decile (1-10)",
            f"{ep} validation: share within 5x (%)",
            f"{ep} validation: share 5-50x (%)",
            f"{ep} validation: share >50x (%)",
            f"{ep} held-out error of this exact group (log10)",
            f"{ep} training measurements of this exact group (n)",
            f"{ep} reported experimental median (log10)",
            f"{ep} reported experimental unit",
            f"{ep} reliability note",
        ]
    return cols + ["Reliability regime"]


def detail_columns() -> list[str]:
    return _detail_columns()


def all_reliability_columns() -> list[str]:
    return badge_columns() + detail_columns()


_REASON_TEXT = {
    "no_comparable_neighbours": "Too little comparable data nearby",
    "no_table": "No validation statistics for this endpoint",
}


def _row_from_payload(payload: dict) -> dict:
    row: dict = {"Reliability regime": payload["regime"]}
    for en in payload["endpoints"]:
        ep = en["endpoint"]
        row[f"{ep} reliability"] = en["reliability"]
        row[f"{ep} reliability score"] = en["score"]
        row[f"{ep} reliability decile (1-10)"] = en["decile"]
        pct = (en.get("statement") or {}).get("pct")
        if pct:
            row[f"{ep} validation: share within 5x (%)"] = pct[0]
            row[f"{ep} validation: share 5-50x (%)"] = pct[1]
            row[f"{ep} validation: share >50x (%)"] = pct[2]
        exact = en.get("exact_match")
        if exact:
            row[f"{ep} held-out error of this exact group (log10)"] = exact["error_log10"]
            row[f"{ep} training measurements of this exact group (n)"] = exact["n_measurements"]
        reported = en.get("reported")
        if reported and reported.get("value_log10") is not None:
            row[f"{ep} reported experimental median (log10)"] = reported["value_log10"]
            row[f"{ep} reported experimental unit"] = reported["unit"]
        if en["reliability"] == NO_ESTIMATE:
            row[f"{ep} reliability note"] = _REASON_TEXT.get(en.get("reason"), en.get("reason"))
    return row


def assess_reliability(
    df: pd.DataFrame,
    cls_embeddings: Optional[np.ndarray],
    valid_index: pd.Index,
    taxid: str,
    effect: str,
    has_training_data: bool,
) -> tuple[pd.DataFrame, dict]:
    """Return ``(columns, payloads)`` aligned to ``df.index``.

    ``cls_embeddings`` has one row per entry of ``valid_index`` (rows with parseable SMILES, in
    that order). ``payloads`` maps df index label -> card payload for assessed rows.
    """
    cols = all_reliability_columns()
    out = pd.DataFrame(np.nan, index=df.index, columns=cols, dtype=object)
    for c in badge_columns():
        out[c] = INVALID_SMILES
    payloads: dict = {}

    out.loc[valid_index, badge_columns()] = NOT_AVAILABLE
    service = load_reliability_service()
    if service is None or cls_embeddings is None or len(valid_index) == 0 or not has_training_data:
        if service is not None and not has_training_data:
            out.loc[valid_index, "Reliability regime"] = "species not in training data"
        return out, payloads

    smiles = df.loc[valid_index, "inference_smiles"].tolist()
    species = df.loc[valid_index, "Species latin name"].iloc[0]
    try:
        results = service.assess_batch(
            cls_embeddings,
            smiles=smiles,
            effect=effect,
            taxid=taxid,
            subtitle=[f"{species}, {effect}"] * len(smiles),
            title=[s[:60] for s in smiles],
        )
    except Exception as exc:
        logger.error(f"Reliability assessment failed: {exc}")
        return out, payloads

    for idx, payload in zip(valid_index, results):
        payloads[idx] = payload
        for k, v in _row_from_payload(payload).items():
            out.at[idx, k] = v
    return out, payloads


def style_badges(df: pd.DataFrame):
    """Pandas Styler colouring the reliability badge columns (for ``st.dataframe``)."""
    cols = [c for c in badge_columns() if c in df.columns]

    def colour(v):
        bg = BADGE_COLORS.get(v, NOT_AVAILABLE_COLOR)
        return f"background-color: {bg}; color: white"

    return df.style.map(colour, subset=cols)


def reliability_legend() -> pd.DataFrame:
    """Level definitions plus package version, for the XLSX legend sheet."""
    rows = [
        ("High", "In validation, at least 80% of predictions with a similar score were within 5x of the measured value."),
        ("Moderate", "In validation, between 50% and 80% of predictions with a similar score were within 5x of the measured value."),
        ("Low", "In validation, fewer than 50% of predictions with a similar score were within 5x of the measured value."),
        ("No estimate", "Too little comparable training data nearby (or no validation statistics) to estimate reliability."),
        (NOT_AVAILABLE, "Reliability is not estimated for species without training data, or if the reliability index is unavailable."),
        ("Note", "Levels are descriptive, based on cross-validation of the final model; they are not calibrated probabilities. "
                 "Reliability depends on SMILES, effect and species only."),
        ("trident_2_reliability version", str(RELIABILITY_VERSION)),
    ]
    return pd.DataFrame(rows, columns=["Level", "Meaning"])


def to_xlsx_bytes(results: pd.DataFrame) -> bytes:
    """Full results (incl. reliability detail columns) plus a legend sheet, as XLSX bytes."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Predictions", index=False)
        reliability_legend().to_excel(writer, sheet_name="Reliability legend", index=False)
    return buffer.getvalue()
