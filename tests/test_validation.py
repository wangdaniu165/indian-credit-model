# tests/test_validation.py
from indian_credit_model.validation.validate import validate
from indian_credit_model.data_structures import AnchorPoint, AnchorTable


def test_validate_passes_on_calibrated(calibrated_port):
    anchors = AnchorTable(points=[
        AnchorPoint("consumer", "gnpa_ratio", 0.012, "test", "2025-03"),
        AnchorPoint("consumer", "collection_efficiency", 0.90, "test", "2025-09"),
        AnchorPoint("consumer", "prepayment_cpr_annual", 0.12, "test", "2025-09"),
    ])
    rep = validate(calibrated_port, anchors, {})
    assert rep.passed


def test_validate_fails_on_wrong_anchor(calibrated_port):
    anchors = AnchorTable(points=[AnchorPoint("consumer", "gnpa_ratio", 0.50, "test", "2025-03")])
    rep = validate(calibrated_port, anchors, {})
    assert not rep.passed


def test_validate_fails_on_missing_anchor(calibrated_port):
    anchors = AnchorTable(points=[])
    rep = validate(calibrated_port, anchors, {})
    assert not rep.passed
