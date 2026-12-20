# tests/test_data_structures.py
import numpy as np
from indian_credit_model.data_structures import (
    Segment, DelinquencyState, LoanFeatures, Loan, SynthesisParams, SynthesisConfig,
)


def test_enums_exist():
    assert Segment.CONSUMER.value == "consumer"
    assert DelinquencyState.D60.value == 2


def test_loan_dataclasses():
    f = LoanFeatures(income=50000.0, dti=0.30, bureau_score=720, employment_type="salaried",
                     loan_purpose="personal", loan_amount=500000.0, tenor_months=36, coupon=0.12)
    loan = Loan(loan_id="L1", segment=Segment.CONSUMER, product="personal_loan",
                orig_month=0, features=f, latent_score=0.05)
    assert loan.features.dti == 0.30
    assert loan.segment is Segment.CONSUMER


def test_synthesis_defaults():
    params = SynthesisParams()
    cfg = SynthesisConfig()
    assert cfg.n_months == 120 and cfg.steady_state_window == 24
