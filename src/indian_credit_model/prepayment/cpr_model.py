"""Competing-risk prepayment model (conditional prepayment rate, CPR)."""
import numpy as np
import pandas as pd

from indian_credit_model.data_structures import CPRResult

_PREPAID = 5
_ON_BOOK = {0, 1, 2, 3}


def fit_cpr(panel: pd.DataFrame) -> CPRResult:
    if panel.empty:
        return CPRResult(cpr_by_month=np.array([]), annual_cpr=0.0)

    max_month = int(panel["month"].max())
    window = panel[panel["month"] >= max_month - 23]  # last 24 months

    cpr_by_month = []
    for m in np.sort(window["month"].unique()):
        rows = window[window["month"] == m]
        n_prepay = int((rows["state"] == _PREPAID).sum())
        n_risk = int(rows["state"].isin(_ON_BOOK).sum())
        smm = n_prepay / n_risk if n_risk > 0 else 0.0
        cpr_by_month.append(1.0 - (1.0 - smm) ** 12)

    n_prepay_total = int((window["state"] == _PREPAID).sum())
    n_risk_total = int(window["state"].isin(_ON_BOOK).sum())
    smm_flat = n_prepay_total / n_risk_total if n_risk_total > 0 else 0.0
    annual_cpr = 1.0 - (1.0 - smm_flat) ** 12

    return CPRResult(cpr_by_month=np.asarray(cpr_by_month), annual_cpr=float(annual_cpr))
