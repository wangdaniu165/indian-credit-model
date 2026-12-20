# tests/test_validation.py
import pathlib

from indian_credit_model.anchors.anchor_store import load_anchor_table
from indian_credit_model.validation.validate import validate
from indian_credit_model.data_structures import AnchorPoint, AnchorTable

_ANCHORS = pathlib.Path(__file__).resolve().parent.parent / "data" / "anchors_consumer.csv"


def test_validate_passes_on_calibrated(calibrated_port):
    anchors = load_anchor_table(str(_ANCHORS))  # validate against the real anchor CSV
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
