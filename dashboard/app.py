"""ExpAI security dashboard.

Run from the repo root, after the pipeline (see README):

    streamlit run dashboard/app.py

Pages: overview, flow explorer (alerts + SHAP explanations), models, shift test,
calibration & cost. Everything is read from reports/ and models/; nothing is trained here.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import theme  # noqa: E402

st.set_page_config(page_title="ExpAI · intrusion detection", page_icon="●", layout="wide")
theme.apply()

VIEWS = ROOT / "dashboard" / "views"
pages = [
    st.Page(VIEWS / "overview.py", title="Overview", default=True),
    st.Page(VIEWS / "explorer.py", title="Flow explorer"),
    st.Page(VIEWS / "models.py", title="Models"),
    st.Page(VIEWS / "shift.py", title="Shift test"),
    st.Page(VIEWS / "calibration.py", title="Calibration & cost"),
]
st.logo(str(ROOT / "dashboard" / "logo.svg"), size="small")
st.navigation(pages, position="top").run()
