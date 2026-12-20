# tests/test_cli.py
from indian_credit_model.cli import main


def test_generate_command(tmp_path):
    main(["generate", "--n-loans", "1000", "--out", str(tmp_path), "--seed", "42"])
    assert (tmp_path / "originations.csv").exists()
