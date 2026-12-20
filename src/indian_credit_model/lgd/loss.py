"""Expected-loss component: EL = PD × EAD × LGD."""
import pandas as pd

from indian_credit_model.data_structures import ScorecardResult


def expected_loss(pd_: float, ead: float, lgd: float) -> float:
    return pd_ * ead * lgd


def portfolio_el(originations: pd.DataFrame, scorecard: ScorecardResult, lgd: float) -> float:
    pd_mean = float(scorecard.score_to_pd["pd"].mean())
    ead_mean = float(originations["loan_amount"].mean())
    return expected_loss(pd_mean, ead_mean, lgd)
