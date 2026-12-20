"""ParetoPilot on Streamlit — embeds the actual React frontend.

This serves the SAME built frontend as the localhost app
(``frontend/dist``, copied into ``streamlit_components/pareto_app`` by
``frontend/embed_streamlit.py``), so layout, sizing and behaviour are
identical — there is no recreated Streamlit UI and no pre-filled input.

The embedded app runs in browser "local mode" (see
``frontend/src/lib/api.js`` / ``localApi.js``): Ask executes against the
VISITOR's own Ollama (127.0.0.1:11434) with streaming, dynamic model
discovery, invoice/ticket schema extraction, calculator/summarize/code
handling, while Search/Models/Reports use the committed sample snapshot
(``frontend/public/sample.json``) plus the visitor's local run records.

Note: Chrome blocks HTTPS pages from calling loopback Ollama (Private
Network Access); where blocked, Ask shows an error instead of fake results.
The full app (FastAPI routing + verification) runs locally — see README.md.

Deploy: share.streamlit.io -> New app -> repo techcode20/pareto-pilot,
branch main, main file streamlit_app.py (dashboard.py forwards here too).
Rebuild after frontend changes: ``npm --prefix frontend run build`` then
``python frontend/embed_streamlit.py``.
"""
import pathlib
import sys

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="ParetoPilot", layout="wide",
                   initial_sidebar_state="collapsed")

# Full-bleed: the embedded React app provides its own header/cards/spacing,
# exactly as on localhost. Only suppress Streamlit chrome.
st.markdown(
    """
    <style>
    header[data-testid="stHeader"], footer, #MainMenu,
    [data-testid="stSidebar"], [data-testid="stDecoration"],
    [data-testid="stStatusWidget"], #stDecoration { display: none !important; }
    .stApp { background: #F5F6F8; }
    .block-container { padding: 0 !important; max-width: 100% !important; }
    [data-testid="stVerticalBlock"] { gap: 0 !important; }
    iframe[title*="pareto"] { width: 100% !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

_pareto_app = st.components.v1.declare_component(
    "pareto_app",
    path=str(ROOT / "streamlit_components" / "pareto_app"),
)

# No args: the React app renders its empty idle state (placeholder only,
# no default invoice) exactly like localhost. The injected protocol
# script reports frame height dynamically as the app content changes.
_pareto_app(height=1200, key="pareto_app")
