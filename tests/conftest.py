import pathlib

import numpy as np
import pytest

from indian_credit_model.data_structures import Segment, SynthesisConfig, SynthesisParams
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio

_ANCHORS = pathlib.Path(__file__).resolve().parent.parent / "data" / "anchors_consumer.csv"


@pytest.fixture(scope="session")
def port():
    """Default-params portfolio (~30% default rate) — enough defaults for the scorecard."""
    rng = np.random.default_rng(42)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(20000, Segment.CONSUMER, rng)
    return simulate_portfolio(orig, SynthesisParams(), cfg, rng)


@pytest.fixture(scope="session")
def calibrated_port():
    """Anchor-calibrated portfolio (GNPA 1.2%, CPR 12%) for prepayment and validation tests."""
    from indian_credit_model.anchors.anchor_store import load_anchor_table
    from indian_credit_model.synthesis.calibrator import calibrate

    anchors = load_anchor_table(str(_ANCHORS))
    rng = np.random.default_rng(7)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    params = calibrate(anchors, cfg, rng)
    orig = generate_originations(50000, Segment.CONSUMER, rng)
    return simulate_portfolio(orig, params, cfg, rng)
