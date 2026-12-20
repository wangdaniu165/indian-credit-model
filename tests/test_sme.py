# tests/test_sme.py
import numpy as np
from indian_credit_model.data_structures import Segment, SynthesisConfig, AnchorPoint, AnchorTable
from indian_credit_model.synthesis.calibrator import calibrate
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio


def test_sme_pipeline_runs_and_reproduces_anchor():
    anchors = AnchorTable(points=[AnchorPoint("sme", "gnpa_ratio", 0.06, "test", "2025-03")])
    rng = np.random.default_rng(0)
    cfg = SynthesisConfig(n_months=120, segment=Segment.SME)
    params = calibrate(anchors, cfg, rng)
    orig = generate_originations(50000, Segment.SME, rng)
    assert (orig["product"] == "business_loan").all()
    port = simulate_portfolio(orig, params, cfg, rng)
    last = port.panel[port.panel["month"] >= 96]
    d90 = (last["state"] == 3).mean()
    assert abs(d90 - 0.06) / 0.06 <= 0.10
