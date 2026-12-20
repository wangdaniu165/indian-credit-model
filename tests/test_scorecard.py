# tests/test_scorecard.py
import numpy as np
from indian_credit_model.pd_model.scorecard import fit_scorecard


def test_scorecard_discriminative_and_not_tautological(port):
    res = fit_scorecard(port.originations)
    assert 0.5 < res.auc <= 1.0
    assert 0.0 < res.ks <= 1.0
    assert len(res.coefs) >= 4
    assert res.auc_out_of_time < res.auc   # feature noise + temporal split => not tautological
