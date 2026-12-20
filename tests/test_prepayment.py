# tests/test_prepayment.py
import numpy as np
from indian_credit_model.prepayment.cpr_model import fit_cpr
from indian_credit_model.data_structures import AnchorPoint, AnchorTable


def test_cpr_matches_anchor(calibrated_port):
    cpr = fit_cpr(calibrated_port.panel)
    anchor = AnchorTable(points=[AnchorPoint("consumer", "prepayment_cpr_annual", 0.12, "test", "2025-09")])
    target = anchor.get("consumer", "prepayment_cpr_annual")
    assert abs(cpr.annual_cpr - target) / target <= 0.10
