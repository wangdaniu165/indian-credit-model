# tests/test_report.py
import pandas as pd

from indian_credit_model.data_structures import ValidationReport
from indian_credit_model.reporting.report import write_report


def fake_report():
    return ValidationReport(
        comparisons=pd.DataFrame([
            {"metric": "gnpa_ratio", "anchor": 0.012, "synthetic": 0.0121,
             "rel_error": 0.008, "within_tolerance": True},
        ]),
        passed=True,
        diagnostics={},
    )


def test_write_report(tmp_path):
    out = write_report(fake_report(), str(tmp_path))
    assert (tmp_path / "report.md").exists()
    assert "synthetic" in (tmp_path / "report.md").read_text().lower()  # honesty label
