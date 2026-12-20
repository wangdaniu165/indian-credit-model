"""Logistic-regression PD scorecard at origination."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from indian_credit_model.data_structures import ScorecardResult

_FEATURES = ["income", "dti", "bureau_score", "loan_amount", "tenor_months", "coupon"]


def _ks(y: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    y_sorted = y[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    cum_pos = np.cumsum(y_sorted)
    cum_neg = np.arange(1, len(y) + 1) - cum_pos
    tpr = cum_pos / n_pos
    fpr = cum_neg / n_neg
    return float(np.max(np.abs(tpr - fpr)))


def fit_scorecard(originations: pd.DataFrame) -> ScorecardResult:
    df = originations
    median = df["orig_month"].median()
    train = df[df["orig_month"] < median]
    test = df[df["orig_month"] >= median]

    X_train = train[_FEATURES].to_numpy()
    y_train = train["default_flag"].astype(int).to_numpy()
    X_test = test[_FEATURES].to_numpy()
    y_test = test["default_flag"].astype(int).to_numpy()

    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=1000).fit(scaler.transform(X_train), y_train)

    auc = float(roc_auc_score(y_train, clf.predict_proba(scaler.transform(X_train))[:, 1]))
    auc_out_of_time = float(roc_auc_score(y_test, clf.predict_proba(scaler.transform(X_test))[:, 1]))

    train_scores = clf.predict_proba(scaler.transform(X_train))[:, 1]
    ks = _ks(y_train, train_scores)

    coefs = dict(zip(_FEATURES, clf.coef_[0].tolist()))

    log_odds = clf.decision_function(scaler.transform(X_test))
    score = 600.0 + 20.0 * log_odds
    pd_est = clf.predict_proba(scaler.transform(X_test))[:, 1]
    score_to_pd = pd.DataFrame({"score": score, "pd": pd_est})
    score_to_pd["bucket"] = pd.qcut(score_to_pd["score"], 10, labels=False, duplicates="drop")
    score_to_pd = score_to_pd.groupby("bucket").agg(score=("score", "mean"), pd=("pd", "mean")).reset_index(drop=True)

    return ScorecardResult(
        coefs=coefs,
        intercept=float(clf.intercept_[0]),
        auc=auc,
        ks=ks,
        score_to_pd=score_to_pd,
        auc_out_of_time=auc_out_of_time,
    )
