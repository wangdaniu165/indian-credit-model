"""Streamlit dashboard for the Indian consumer credit model."""
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Indian Consumer Credit Model", layout="wide")
st.title("Indian Consumer Credit Model")
st.markdown(
    "Synthetic loan-level data calibrated to real public Indian benchmarks "
    "(RBI GNPA, credit-bureau delinquency, securitization pool performance)."
)

OUT = "output"

st.header("Anchor reproduction")
vcsv = os.path.join(OUT, "validation.csv")
if os.path.exists(vcsv):
    st.dataframe(pd.read_csv(vcsv), use_container_width=True)
else:
    st.info("Run `icr validate` to produce validation.csv")

st.header("Model metrics")
mjson = os.path.join(OUT, "models.json")
if os.path.exists(mjson):
    st.json(open(mjson).read())
else:
    st.info("Run `icr run-models` to produce models.json")
