"""Look of the dashboard: colours, the CSS on top of Streamlit's dark theme, small HTML blocks.

The base colours live in .streamlit/config.toml; this file adds what the theme cannot do
(tabular numbers, the KPI strip, section labels, the queue list) and gives the charts the
same palette.
"""

from __future__ import annotations

from html import escape

import streamlit as st

BG = "#0f1012"
SURFACE = "#16181b"
SURFACE_2 = "#1a1c20"
LINE = "#24272c"
LINE_2 = "#2c3036"
TEXT = "#e8e8e6"
TEXT_2 = "#c4c7cc"
MUTED = "#9a9ea6"
FAINT = "#6f747c"
ACCENT = "#f0b44c"
ATTACK = "#eb6263"
BENIGN = "#338ced"
BAR = "#3a3e45"

MONO = "'IBM Plex Mono', ui-monospace, monospace"
SANS = "'IBM Plex Sans', system-ui, sans-serif"

# Same order as theme.chartCategoricalColors in .streamlit/config.toml
MODEL_COLORS = {"logreg": "#338ced", "rf": "#e76624", "xgb": "#00a888", "mlp": "#d28e05"}

CSS = f"""
<style>
.block-container {{ padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1480px; }}
[data-testid="stHeader"] {{ background: {BG}; border-bottom: 1px solid {LINE}; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
code, .mono {{ font-family: {MONO}; font-variant-numeric: tabular-nums; }}

.xa-label {{ font-family: {MONO}; font-size: 11px; font-weight: 500; letter-spacing: 0.1em;
  text-transform: uppercase; color: {MUTED}; margin: 0 0 10px 0; }}
.xa-meta {{ font-family: {MONO}; font-size: 12px; color: {MUTED}; }}
.xa-note {{ font-size: 12px; color: {MUTED}; line-height: 1.5; }}

.xa-kpis {{ display: flex; flex-wrap: wrap; gap: 1px; background: {LINE}; border: 1px solid {LINE};
  border-radius: 4px; overflow: hidden; margin: 4px 0 18px 0; }}
.xa-kpi {{ flex: 1 1 160px; background: {BG}; padding: 14px 20px; display: flex;
  align-items: baseline; gap: 10px; }}
.xa-kpi b {{ font-family: {MONO}; font-size: 22px; font-weight: 500; color: {TEXT};
  font-variant-numeric: tabular-nums; }}
.xa-kpi span {{ font-size: 12px; color: {MUTED}; }}

.xa-verdict {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
  gap: 16px; margin-bottom: 8px; }}
.xa-verdict h2 {{ font-size: 38px; font-weight: 500; margin: 6px 0 0 0; padding: 0; line-height: 1.1; }}
.xa-score {{ font-family: {MONO}; font-size: 38px; font-weight: 500; line-height: 1; }}
.xa-score-cap {{ font-size: 12px; color: {MUTED}; margin-top: 6px; }}
.xa-why {{ font-size: 15px; line-height: 1.6; color: {TEXT_2}; max-width: 720px; margin: 8px 0 18px 0; }}

.xa-pill {{ display: inline-block; font-family: {MONO}; font-size: 11px; padding: 2px 8px;
  border-radius: 3px; border: 1px solid {LINE_2}; color: {TEXT_2}; }}
.xa-pill.attack {{ border-color: {ATTACK}; color: {ATTACK}; }}
.xa-pill.benign {{ border-color: {LINE_2}; color: {MUTED}; }}

.xa-legend {{ display: flex; gap: 16px; font-size: 11px; color: {MUTED}; }}
.xa-legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 6px; vertical-align: -1px; }}

div[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 4px; }}
</style>
"""


def apply() -> None:
    st.html(CSS)


def label(text: str) -> None:
    """Small mono caps label above a section."""
    st.html(f'<div class="xa-label">{escape(text)}</div>')


def note(text: str) -> None:
    st.html(f'<div class="xa-note">{escape(text)}</div>')


def kpis(items: list[tuple[str, str]]) -> None:
    """A strip of (value, label) pairs."""
    cells = "".join(
        f'<div class="xa-kpi"><b>{escape(v)}</b><span>{escape(k)}</span></div>' for v, k in items
    )
    st.html(f'<div class="xa-kpis">{cells}</div>')


def legend(items: list[tuple[str, str]]) -> str:
    """HTML for a colour legend: [(colour, text), ...]."""
    return '<div class="xa-legend">' + "".join(
        f'<span><i style="background:{c}"></i>{escape(t)}</span>' for c, t in items
    ) + "</div>"


def fmt(x, nd: int = 3) -> str:
    try:
        if x is None or x != x:
            return "–"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)
