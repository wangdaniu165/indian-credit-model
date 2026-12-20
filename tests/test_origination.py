# tests/test_origination.py
import numpy as np
import pandas as pd
from indian_credit_model.data_structures import Segment
from indian_credit_model.synthesis.origination import generate_originations


def test_origination_deterministic_and_valid():
    rng = np.random.default_rng(0)
    df = generate_originations(1000, Segment.CONSUMER, rng)
    assert df.shape == (1000, 13)
    assert df["latent_score"].between(0, 1).all()
    assert df["tenor_months"].between(6, 60).all()


def test_same_seed_same_output():
    df1 = generate_originations(500, Segment.CONSUMER, np.random.default_rng(7))
    df2 = generate_originations(500, Segment.CONSUMER, np.random.default_rng(7))
    pd.testing.assert_frame_equal(df1, df2)
