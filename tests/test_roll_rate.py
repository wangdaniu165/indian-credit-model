# tests/test_roll_rate.py
import numpy as np
from indian_credit_model.roll_rate.transition_matrix import estimate_transition_matrix, roll_forward


def test_transition_matrix_row_stochastic():
    # synthetic panel: 3 states, known counts
    import pandas as pd
    panel = pd.DataFrame({"loan_id": [1, 1, 2, 2, 3, 3], "month": [0, 1, 0, 1, 0, 1],
                          "state": [0, 0, 0, 1, 0, 0]})
    tm = estimate_transition_matrix(panel)
    np.testing.assert_allclose(tm.matrix.sum(axis=1), 1.0)


def test_roll_forward_converges():
    # a matrix where CURRENT -> D60 eventually, D60 absorbing
    M = np.array([[0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    dist = roll_forward(M, np.array([1.0, 0.0, 0.0]), 30)
    assert dist[-1, 0] < 0.1   # current drains
    assert dist[-1, 1] > 0.8   # into D60
