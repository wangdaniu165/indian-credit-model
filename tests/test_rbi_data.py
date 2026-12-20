# tests/test_rbi_data.py
import pathlib

import pandas as pd

_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "rbi_sectoral_gnpa.csv"


def test_rbi_sectoral_csv_exists_and_well_formed():
    assert _PATH.exists(), "run `icr download-anchors` to (re)generate the dataset"
    df = pd.read_csv(_PATH)
    assert {"period", "retail_gnpa_pct", "industry_gnpa_pct"} <= set(df.columns)
    assert len(df) >= 40  # ~50 quarters from 2014
    assert df["retail_gnpa_pct"].between(0, 20).all()
    assert df["industry_gnpa_pct"].dropna().between(0, 30).all()
