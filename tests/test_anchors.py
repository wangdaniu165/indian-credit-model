# tests/test_anchors.py
from indian_credit_model.anchors.anchor_store import load_anchor_table
import pandas as pd, pathlib


def test_load_anchor_table(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame([{"segment": "consumer", "metric": "gnpa_ratio", "value": 0.012,
                   "source": "RBI DBIE", "as_of": "2025-03"}]).to_csv(p, index=False)
    t = load_anchor_table(str(p))
    assert abs(t.get("consumer", "gnpa_ratio") - 0.012) < 1e-9
