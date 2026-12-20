# tests/test_loss.py
from indian_credit_model.lgd.loss import expected_loss


def test_expected_loss_formula():
    assert expected_loss(0.05, 100000.0, 0.70) == 3500.0


def test_el_zero_when_no_default():
    assert expected_loss(0.0, 100000.0, 0.70) == 0.0
