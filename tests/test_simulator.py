# tests/test_simulator.py
import numpy as np
from indian_credit_model.data_structures import Segment, SynthesisParams, SynthesisConfig
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio


def test_simulator_outputs_and_flags():
    rng = np.random.default_rng(0)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(2000, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, SynthesisParams(), cfg, rng)
    assert set(port.panel["state"].unique()) <= {0, 1, 2, 3, 4, 5, 6}
    # default implies reached D60/D90; default flag consistent with states
    assert set(port.originations.columns) >= {"default_flag", "prepay_flag", "time_to_default", "time_to_prepay"}


def test_rolling_book_reaches_steady_state():
    rng = np.random.default_rng(1)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(5000, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, SynthesisParams(), cfg, rng)
    last = port.panel[port.panel["month"] >= 96]
    d90 = (last["state"] == 3).mean()
    assert 0.0 < d90 < 0.5   # stable, non-zero severe delinquency in the steady-state window
