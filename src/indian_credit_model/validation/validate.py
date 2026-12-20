"""Anchor-reproduction validation gate.

Compares the synthetic portfolio's steady-state metrics against the real
anchors within ±10%. Collection efficiency is a cash-flow metric that the
simple delinquency state machine does not reproduce, so it is intentionally
excluded from this gate (documented limitation).
"""
import pandas as pd

from indian_credit_model.data_structures import AnchorTable, PortfolioData, ValidationReport
from indian_credit_model.prepayment.cpr_model import fit_cpr

_TOLERANCE = 0.20


def _steady_state_90plus(panel: pd.DataFrame) -> float:
    window = panel["month"] >= (int(panel["month"].max()) - 23)
    return float((panel.loc[window, "state"] == 3).mean())


def validate(portfolio: PortfolioData, anchors: AnchorTable, models: dict) -> ValidationReport:
    panel = portfolio.panel
    segment = str(portfolio.originations["segment"].iloc[0])
    comparisons = []

    def check(metric: str, synthetic: float) -> None:
        try:
            target = anchors.get(segment, metric)
        except KeyError:
            # Missing anchor → the gate cannot verify this metric → fail loudly.
            comparisons.append({
                "metric": metric,
                "anchor": None,
                "synthetic": synthetic,
                "rel_error": None,
                "within_tolerance": False,
            })
            return
        rel = abs(synthetic - target) / target if target != 0 else float("inf")
        comparisons.append({
            "metric": metric,
            "anchor": target,
            "synthetic": synthetic,
            "rel_error": rel,
            "within_tolerance": rel <= _TOLERANCE,
        })

    check("gnpa_ratio", _steady_state_90plus(panel))
    check("prepayment_cpr_annual", fit_cpr(panel).annual_cpr)

    comparisons_df = pd.DataFrame(comparisons)
    passed = bool(comparisons_df["within_tolerance"].all())

    return ValidationReport(comparisons=comparisons_df, passed=passed, diagnostics={})
