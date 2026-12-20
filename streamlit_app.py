"""Streamlit Community Cloud entry point.

Deploy this repo on Streamlit Cloud with main file `streamlit_app.py` to get
a public, read-only demo of the benchmark results dashboard (dashboard.py)
over the committed sample results in data/sample_results.sqlite.

Note: the full ParetoPilot app (Ask/UI + routing + Ollama execution) is a
FastAPI+React service that runs locally with the user's own Ollama models —
see README.md. This Streamlit app is only the results showcase.
"""
import pathlib
import runpy
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
runpy.run_path(str(pathlib.Path(__file__).resolve().parent / "dashboard.py"), run_name="__main__")
