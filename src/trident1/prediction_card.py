"""Single-prediction card for the TRIDENT-1 page (one endpoint at a time), styled like the TRIDENT-2 cards."""
import pandas as pd

from src.trident2.reliability import (
    EXPERIMENTAL_COLOR,
    NOT_AVAILABLE_COLOR,
    _CARD_BORDER,
    _CARD_INK,
    _CARD_MUTED,
    _e,
    _missing,
    _pill,
    format_number,
)


def build_trident1_card_html(row: pd.Series, endpoint: str) -> str:
    """One card: predicted value (mg/L), training-data badge, and cosine similarity to the training set."""
    val = row.get("predictions (mg/L)")
    if _missing(val):
        value_html = f"<span style='font-size:26px;font-weight:700;color:{_CARD_MUTED}'>&ndash;</span>"
    else:
        value_html = (f"<span style='font-size:26px;font-weight:700;color:{_CARD_INK}'>{format_number(val)}</span>"
                      f"<span style='font-size:13px;color:{_CARD_MUTED};margin-left:4px'>mg/L</span>")

    in_training = row.get("endpoint match") == 1
    exp = _pill("Experimental data available", EXPERIMENTAL_COLOR, "font-size:11px") if in_training else ""

    def sim(key: str) -> str:
        v = row.get(key)
        return "&ndash;" if _missing(v) else f"{float(v):.3f}"

    stats = (
        f"<div style='font-size:12px;color:{_CARD_MUTED};line-height:1.7'>"
        f"Max cosine similarity to training set: <b style='color:{_CARD_INK}'>{sim('max cosine similarity')}</b><br>"
        f"Mean cosine similarity to training set: <b style='color:{_CARD_INK}'>{sim('mean cosine similarity')}</b></div>"
    )
    color = EXPERIMENTAL_COLOR if in_training else NOT_AVAILABLE_COLOR
    return (
        "<div style='font-family:Inter,sans-serif;margin:8px 0'>"
        f"<div style='min-width:0;border:1px solid {_CARD_BORDER};border-radius:8px;padding:12px 14px;"
        f"background:#fff;border-top:4px solid {color}'>"
        f"<div style='font-size:13px;font-weight:700;letter-spacing:.04em;color:{_CARD_MUTED}'>{_e(endpoint)}</div>"
        f"<div style='margin:6px 0 10px 0;white-space:nowrap'>{value_html}</div>"
        f"<div style='min-height:22px;margin-bottom:6px'>{exp}</div>{stats}</div></div>"
    )
