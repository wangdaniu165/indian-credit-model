import numpy as np
import pytest

from indian_credit_model.data_structures import Segment, SynthesisConfig, SynthesisParams
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio


@pytest.fixture(scope="session")
def port():
    rng = np.random.default_rng(42)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(20000, Segment.CONSUMER, rng)
    return simulate_portfolio(orig, SynthesisParams(), cfg, rng)
