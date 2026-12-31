import json
from pathlib import Path
import streamlit as st

report = json.loads((Path(__file__).resolve().parents[1] / "results.json").read_text())
st.title("FormCheck · First missed match")
st.write("Can three earlier goal differences predict a team loss?")
st.table(report["folds"])
st.write("Episode-weighted Brier scores. Lower is better.")
st.json(report["weighted"])
st.caption("Multiple records can refer to the same fixture. These are team results.")
