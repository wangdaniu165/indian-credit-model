# tests/test_calibration.py
import numpy as np
from indian_credit_model.data_structures import Segment, SynthesisConfig, AnchorPoint, AnchorTable
from indian_credit_model.synthesis.calibrator import calibrate
from indian_credit_model.synthesis.simulator import simulate_portfolio
from indian_credit_model.synthesis.origination import generate_originations


def test_calibrated_params_reproduce_anchor():
    anchors = AnchorTable(points=[
        AnchorPoint("consumer", "gnpa_ratio", 0.012, "test", "2025-03"),
        AnchorPoint("consumer", "collection_efficiency", 0.90, "test", "2025-03"),
    ])
    rng = np.random.default_rng(0)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    params = calibrate(anchors, cfg, rng)
    port = simulate_portfolio(generate_originations(50000, Segment.CONSUMER, rng), params, cfg, rng)
    last = port.panel[port.panel["month"] >= 96]
    d90 = (last["state"] == 3).mean()
    assert abs(d90 - 0.012) / 0.012 <= 0.10
