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

import html
import io
import math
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
    )
except Exception as exc:  # pragma: no cover
    logger.warning(f"trident_2_reliability unavailable: {exc}")
    ReliabilityService = None
    RELIABILITY_VERSION = None
    ENDPOINTS = ("EC50", "EC10", "NOEC", "LOEC")
    NO_ESTIMATE = "No estimate"

NOT_AVAILABLE = "Not available"
INVALID_SMILES = "Invalid SMILES"
NOT_AVAILABLE_COLOR = "#6b7280"

# Badge colours (same values as the package, kept here so the app does not depend on its card module).
BADGE_COLORS = {"Higher": "#1b7f5c", "Moderate": "#b7791f", "Lower": "#b3261e", "No estimate": "#6b7280"}
EXPERIMENTAL_COLOR = "#5E81AC"  # app primary (Nord blue)

# Optional override of the data folder; else the package cache / TRIDENT_2_RELIABILITY_DATA.
RELIABILITY_DATA_DIR = os.environ.get("TRIDENT2_RELIABILITY_DIR") or None
# Pre-build the search pools at load (~50 s, ~0.8 GB per regime; fast first query; the deployment default). Set
# TRIDENT2_RELIABILITY_WARM=0 for local dev: loading is then quick and each pool is built lazily on first use.
RELIABILITY_WARM = os.environ.get("TRIDENT2_RELIABILITY_WARM", "1").strip().lower() not in ("0", "false", "no")


@st.cache_resource(show_spinner="Loading prediction-reliability index into memory (this can take a moment)...")
def load_reliability_service() -> Optional["ReliabilityService"]:
    """Load the reliability service once; ``None`` if unavailable (reliability is then skipped)."""
    if ReliabilityService is None:
        return None
    try:
        return ReliabilityService.load(RELIABILITY_DATA_DIR, warm=RELIABILITY_WARM)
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
            f"{ep} experimental data available",
            f"{ep} held-out error of this exact group (log10)",
            f"{ep} error vs experimental median, final model (log10)",
            f"{ep} check original source",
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
        row[f"{ep} experimental data available"] = bool(en.get("experimental_data"))
        row[f"{ep} check original source"] = bool(en.get("check_source"))
        exact = en.get("exact_match")
        if exact:
            if exact.get("error_log10") is not None:
                row[f"{ep} held-out error of this exact group (log10)"] = exact["error_log10"]
            if exact.get("train_error_log10") is not None:
                row[f"{ep} error vs experimental median, final model (log10)"] = exact["train_error_log10"]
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

    for idx, smi, payload in zip(valid_index, smiles, results):
        payload.update(smiles=smi, species=species, effect=effect)  # context for the card title
        payloads[idx] = payload
        for k, v in _row_from_payload(payload).items():
            out.at[idx, k] = v
    return out, payloads


# ---------------------------------------------------------------------------------------------------------------------
# Reliability card (HTML for ``st.markdown(..., unsafe_allow_html=True)``)
# ---------------------------------------------------------------------------------------------------------------------
# Inline styles only, no blank lines and no indentation, so Markdown keeps it as one HTML block.
_NO_ESTIMATE_TEXT = {
    "no_comparable_neighbours": "Too little comparable data nearby to estimate how reliable this prediction is.",
    "no_table": "No validation statistics are available for this endpoint, so the reliability cannot be estimated.",
}
_CARD_INK, _CARD_MUTED, _CARD_BORDER, _CARD_SURFACE = "#3B4252", "#4C566A", "#D8DEE9", "#ECEFF4"
_TD = f"padding:3px 10px;border-bottom:1px solid {_CARD_BORDER};text-align:left"


def _e(x) -> str:
    return html.escape(str(x))


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _fold(log10_error) -> str:
    return "&ndash;" if _missing(log10_error) else f"{10 ** float(log10_error):.3g}&times;"


def _err(log10_error) -> str:
    return "&ndash;" if _missing(log10_error) else f"{log10_error:.2f} ({10 ** log10_error:.1f}&times;)"


def _pct(v) -> str:
    return "&ndash;" if _missing(v) else f"{v:.1%}"


def _pill(text: str, color: str, extra: str = "") -> str:
    return (f"<span style='display:inline-block;background:{color};color:#fff;border-radius:10px;"
            f"padding:2px 10px;font-size:12px;font-weight:500;{extra}'>{_e(text)}</span>")


def _level_definition(level: str, payload: dict) -> str:
    """Hover text of a level badge, built from the tier and share limits in the payload."""
    g = f"{payload['tiers']['low_fold_change_error_threshold']:g}"
    hi, lo = round(100 * payload["limits"]["high_min_share"]), round(100 * payload["limits"]["low_max_share"])
    tail = f"of predictions with a similar score were within {g}x of the measured value."
    return {
        "Higher": f"In validation, at least {hi}% {tail}",
        "Moderate": f"In validation, between {lo}% and {hi}% {tail}",
        "Lower": f"In validation, fewer than {lo}% {tail}",
    }.get(level, "")


def _decile_table_html(entry: dict, tiers: dict) -> str:
    g, b = f"{tiers['low_fold_change_error_threshold']:g}", f"{tiers['high_fold_change_error_threshold']:g}"
    head = ["Decile", "Median error", "Error IQR (25&ndash;75%)", "Mean error", f"Within {g}&times;", f"{g}&ndash;{b}&times;", f"&gt;{b}&times;", "Reliability"]
    rows = ["<tr>" + "".join(f"<th style='{_TD};font-weight:600'>{h}</th>" for h in head) + "</tr>"]
    for d in entry["deciles"]:
        mine = d["is_query"]
        style = f"background:{_CARD_SURFACE};font-weight:600;" if mine else ""
        label = f"{d['decile']}{' &larr; this prediction' if mine else ''}"
        p25, p75 = d.get("p25"), d.get("p75")
        iqr = "&ndash;" if _missing(p25) or _missing(p75) else f"{p25:.2f}&ndash;{p75:.2f} ({10 ** p25:.1f}&ndash;{10 ** p75:.1f}&times;)"
        cells = [label, _err(d["median"]), iqr, _err(d.get("mean")), _pct(d["within"]), _pct(d["mid"]), _pct(d["beyond"])]
        rows.append(f"<tr style='{style}'>" + "".join(f"<td style='{_TD}'>{c}</td>" for c in cells)
                    + f"<td style='{_TD};color:{BADGE_COLORS.get(d['reliability'], _CARD_MUTED)}'>{_e(d['reliability'])}</td></tr>")
    return f"<table style='border-collapse:collapse;font-size:12px;margin:6px 0;color:{_CARD_INK}'>" + "".join(rows) + "</table>"


def _endpoint_block_html(en: dict, payload: dict) -> str:
    tiers = payload["tiers"]
    level = en["reliability"]
    muted = f"color:{_CARD_MUTED};font-size:12px"
    h = [f"<div style='margin:8px 0;padding-top:8px;border-top:1px solid {_CARD_BORDER}'>",
         f"<span style='display:inline-block;width:52px;font-weight:700'>{_e(en['endpoint'])}</span>",
    ]
    if en.get("experimental_data"):
        h.append(_pill("Experimental data available", EXPERIMENTAL_COLOR, "margin-left:6px"))
    h.append("<span style='margin-left:6px'>Prediction reliability: </span>" + _pill(level, BADGE_COLORS.get(level, NOT_AVAILABLE_COLOR)).replace("<span ", f"<span title='{_e(_level_definition(level, payload))}' ", 1))
    if en.get("experimental_data"):
        parts = []
        rep_ = en.get("reported")
        exact = en.get("exact_match") or {}
        n = exact.get("n_measurements") if exact.get("n_measurements") is not None else (rep_ or {}).get("n_measurements")
        n_txt = "" if n is None else f"{int(n)} measurement{'s' if int(n) != 1 else ''}"
        if rep_ and rep_.get("value_log10") is not None:
            parts.append(f"<b>Experimental data:</b> reported {10 ** float(rep_['value_log10']):.3g} {_e(rep_['unit'])} "
                         f"({'median of ' if n is not None and int(n) != 1 else ''}{n_txt}).")
        else:
            parts.append(f"<b>Experimental data:</b> this combination is in the training data but is proprietary and can't be shown{f' ({n_txt})' if n_txt else ''}.")
        if not _missing(exact.get("train_error_log10")):
            parts.append(f"The model reproduces the experimental median within {_fold(exact['train_error_log10'])}.")
        if not _missing(exact.get("error_log10")):
            parts.append(f"When this combination was held out in validation, the model's error was {_fold(exact['error_log10'])}.")
        parts.append("The reliability is based on held-out errors, so it is, in general, conservative for combinations in the training data.")
        h.append(f"<div style='{muted};font-size:14px;margin-top:6px'>{' '.join(parts)}</div>")
    if en.get("check_source"):
        h.append("<div style='background:#EBCB8B33;border-left:3px solid #D08770;padding:4px 8px;margin-top:6px;font-size:12px'>"
                 "<b>Check the source:</b> compared with the experimental data this prediction is accurate, but the reliability "
                 f"assessment still says &lsquo;{_e(level)}&rsquo;. Consider looking at the original source of the experimental data.</div>")

    if level == "No estimate":
        h.append(f"<div style='{muted};margin-top:4px'>{_e(_NO_ESTIMATE_TEXT.get(en.get('reason'), _NO_ESTIMATE_TEXT['no_table']))}</div>")
    else:
        h.append(
                 f"<details><summary style='cursor:pointer;{muted}'>Details for {_e(en['endpoint'])}</summary>"
                 f"{_decile_table_html(en, tiers)}</details>")
    h.append("</div>")
    return "".join(h)


def build_card_html(payload: dict) -> str:
    """Reliability card for one prediction, built from a package card payload (``df.attrs["reliability_payloads"]``)."""
    h = [f"<div style='font-family:Inter,sans-serif;max-width:760px;border:1px solid {_CARD_BORDER};border-radius:6px;"
         f"padding:12px 16px;margin:10px 0;color:{_CARD_INK};background:#fff'>",
         f"<div style='font-size:15px;font-weight:700'>Prediction reliability for: {_e(payload.get('smiles', payload.get('title', ''))[:60])} | {_e(payload.get('species', ''))} | {_e(payload.get('effect', ''))}</div>",
        ]
    h += [_endpoint_block_html(en, payload) for en in payload["endpoints"]]
    h.append("</div>")
    return "".join(h)


def format_number(x, sig: int = 3) -> str:
    """``sig`` significant figures in plain positional notation (never ``1.17e+03``)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "NaN"
    if not math.isfinite(x):
        return "NaN"
    if x == 0:
        return "0"
    decimals = max(sig - 1 - math.floor(math.log10(abs(x))), 0)
    return f"{round(x, decimals):.{decimals}f}"


def build_prediction_cards_html(row: pd.Series, payload: Optional[dict] = None) -> str:
    """2x2 grid with one card per endpoint (value, reliability badge, experimental-data badge) for a single prediction row."""
    unit = _e(row.get("Concentration unit", ""))
    cards = []
    for ep in ENDPOINTS:
        val = row.get(f"{ep} ({row.get('Concentration unit', '')})")
        level = row.get(f"{ep} reliability")
        level = level if isinstance(level, str) else NOT_AVAILABLE
        if _missing(val) or (isinstance(val, float) and np.isnan(val)):
            value_html = f"<span style='font-size:26px;font-weight:700;color:{_CARD_MUTED}'>&ndash;</span>"
        else:
            value_html = (f"<span style='font-size:26px;font-weight:700;color:{_CARD_INK}'>{format_number(val)}</span>"
                          f"<span style='font-size:13px;color:{_CARD_MUTED};margin-left:4px'>{unit}</span>")
        title = ""
        if payload and level in ("Higher", "Moderate", "Lower"):
            title = f"title='{_e(_level_definition(level, payload))}' "
        badge = _pill(f"Prediction reliability: {level}", BADGE_COLORS.get(level, NOT_AVAILABLE_COLOR), "font-size:11px").replace("<span ", f"<span {title}", 1)
        # Experimental-data row always sits above the reliability badge; it keeps its height when empty so badges align
        exp = _pill("Experimental data available", EXPERIMENTAL_COLOR, "font-size:11px") if row.get(f"{ep} experimental data available") is True else ""
        cards.append(
            f"<div style='min-width:0;border:1px solid {_CARD_BORDER};border-radius:8px;padding:12px 14px;"
            f"background:#fff;border-top:4px solid {BADGE_COLORS.get(level, NOT_AVAILABLE_COLOR)}'>"
            f"<div style='font-size:13px;font-weight:700;letter-spacing:.04em;color:{_CARD_MUTED}'>{_e(ep)}</div>"
            f"<div style='margin:6px 0 10px 0;white-space:nowrap'>{value_html}</div>"
            f"<div style='min-height:22px;margin-bottom:4px'>{exp}</div><div>{badge}</div></div>"
        )
    return f"<div style='font-family:Inter,sans-serif;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:8px 0'>{''.join(cards)}</div>"


def style_badges(df: pd.DataFrame):
    """Pandas Styler for ``st.dataframe``: reliability badge colours + plain (non-exponent) concentration numbers."""
    cols = [c for c in badge_columns() if c in df.columns]
    conc_cols = [c for c in df.columns if any(c.startswith(f"{ep} (") for ep in ENDPOINTS) and " log10(" not in c]

    def colour(v):
        bg = BADGE_COLORS.get(v, NOT_AVAILABLE_COLOR)
        return f"background-color: {bg}; color: white"

    styler = df.style.format(format_number, subset=conc_cols) if conc_cols else df.style
    return styler.map(colour, subset=cols) if cols else styler


def reliability_legend() -> pd.DataFrame:
    """Level definitions plus package version, for the XLSX legend sheet."""
    rows = [
        ("Higher", "In validation, at least 80% of predictions with a similar score were within 5x of the measured value."),
        ("Moderate", "In validation, between 50% and 80% of predictions with a similar score were within 5x of the measured value."),
        ("Lower", "In validation, fewer than 50% of predictions with a similar score were within 5x of the measured value."),
        ("No estimate", "Too little comparable training data nearby (or no validation statistics) to estimate reliability."),
        (NOT_AVAILABLE, "Reliability is not estimated for species without training data, or if the reliability index is unavailable."),
        ("Experimental data available", "The exact SMILES, effect and species combination is in the training data for this endpoint. "
                 "The reliability is based on held-out errors, so it is conservative for such combinations."),
        ("Check original source", "True when the reliability is Lower although the final model reproduces the experimental median within 5x; "
                 "consider consulting the original source of the experimental data."),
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
