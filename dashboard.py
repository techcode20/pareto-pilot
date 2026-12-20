"""Legacy entrypoint shim.

This file used to be the standalone M6 Streamlit viewer. The Streamlit
deployment now serves streamlit_app.py — a recreation of the main
ParetoPilot frontend (Ask/Search/Models/Reports) over the sample benchmark
data. This shim forwards here so that an existing Streamlit Cloud app whose
main file is still set to dashboard.py also shows the correct frontend.
"""
import pathlib
import runpy
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
runpy.run_path(str(pathlib.Path(__file__).resolve().parent / "streamlit_app.py"), run_name="__main__")
