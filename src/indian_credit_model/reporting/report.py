"""Markdown validation report with an honesty disclaimer."""
import os

import pandas as pd

from indian_credit_model.data_structures import ValidationReport

_DISCLAIMER = (
    "This portfolio is **synthetic** loan-level data calibrated to real public "
    "Indian benchmarks (RBI GNPA, credit-bureau delinquency, and securitization "
    "pool performance). It is not real borrower data."
)

_NOT_VALIDATED = (
    "This model calibrates only **three parameters** to real public data — the "
    "consumer default level (RBI retail GNPA), the SME default level (RBI industry "
    "GNPA), and the prepayment level (securitization pool CPR). Every other "
    "parameter is an **assumed default with no data behind it**: the roll rates "
    "(30→60, 30→cure, 60→90, 60→cure), the seasoning curve, the credit-score→default "
    "sensitivity, and LGD. \"PASSED\" therefore means only that the synthetic book "
    "reproduces the three calibrated anchors — it does **not** validate the "
    "loan-level risk dynamics."
)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


def write_report(report: ValidationReport, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    lines = [
        "# Indian Consumer Credit Model — Validation Report",
        "",
        "> " + _DISCLAIMER,
        "",
        "## Anchor reproduction",
        "",
    ]
    if report.comparisons is not None and len(report.comparisons):
        lines.append(_md_table(report.comparisons))
    else:
        lines.append("_no comparisons_")
    lines += [
        "",
        f"**Calibrated anchors:** {'reproduced within tolerance' if report.passed else 'FAILED'}.",
        "",
        "## What is NOT validated (assumed parameters)",
        "",
        "> " + _NOT_VALIDATED,
        "",
    ]

    path = os.path.join(out_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path
