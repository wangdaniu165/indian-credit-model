# tests/test_cli.py
import json

from indian_credit_model.cli import main


def test_generate_command(tmp_path):
    main(["generate", "--n-loans", "1000", "--out", str(tmp_path), "--seed", "42"])
    assert (tmp_path / "originations.csv").exists()


def test_run_models_is_calibrated(tmp_path):
    main(["run-models", "--out", str(tmp_path)])
    with open(tmp_path / "models.json") as f:
        models = json.load(f)
    assert abs(models["annual_cpr"] - 0.12) / 0.12 <= 0.15  # calibrated, not the ~0.29 default


def test_report_command(tmp_path):
    main(["report", "--out", str(tmp_path)])
    assert (tmp_path / "report.md").exists()
