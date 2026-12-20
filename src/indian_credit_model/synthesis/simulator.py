"""Monthly competing-risk Markov portfolio simulator (rolling origination).

Each loan transitions month-by-month through the delinquency ladder
`CURRENT -> D30 -> D60 -> D90 -> RECOVERED`, with prepayment and maturity
as competing absorbing states. Default is defined as reaching D60 (or D90).
"""
import numpy as np
import pandas as pd

from indian_credit_model.data_structures import (
    DelinquencyState,
    PortfolioData,
    SynthesisConfig,
    SynthesisParams,
)

_REFERENCE_RATE = 0.13  # current market rate for the rate-incentive prepay term


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def simulate_portfolio(
    originations: pd.DataFrame,
    params: SynthesisParams,
    config: SynthesisConfig,
    rng: np.random.Generator,
) -> PortfolioData:
    n_loans = len(originations)
    n_months = config.n_months

    orig_month = originations["orig_month"].to_numpy()
    tenor = originations["tenor_months"].to_numpy()
    latent = originations["latent_score"].to_numpy()
    coupon = originations["coupon"].to_numpy()
    loan_amount = originations["loan_amount"].to_numpy()
    loan_ids = originations["loan_id"].to_numpy()

    state = np.full(n_loans, -1, dtype=int)
    months_in_d90 = np.zeros(n_loans, dtype=int)

    default_flag = np.zeros(n_loans, dtype=bool)
    prepay_flag = np.zeros(n_loans, dtype=bool)
    time_to_default = np.full(n_loans, -1, dtype=int)
    time_to_prepay = np.full(n_loans, -1, dtype=int)
    defaulted_balance = np.zeros(n_loans, dtype=float)

    panel_ids: list = []
    panel_months: list = []
    panel_states: list = []

    for t in range(n_months):
        state[orig_month == t] = int(DelinquencyState.CURRENT)
        onbook = (state >= 0) & (state < int(DelinquencyState.RECOVERED))
        idx = np.where(onbook)[0]

        if idx.size:
            s = state[idx]  # start-of-month state (frozen for this month's masks)

            # CURRENT -> mature / default (to D30) / prepay
            cur = idx[s == int(DelinquencyState.CURRENT)]
            if cur.size:
                age_cur = t - orig_month[cur]
                mature = age_cur >= tenor[cur]
                if mature.any():
                    state[cur[mature]] = int(DelinquencyState.MATURED)
                rem = cur[~mature]
                if rem.size:
                    a = age_cur[~mature]
                    p_d = _sigmoid(
                        params.base_logit_default
                        + params.risk_coef * (latent[rem] - 0.05)
                        + params.seasoning_scale * a / 24.0
                    )
                    p_p = _sigmoid(
                        params.prepay_base
                        + params.prepay_rate_sensitivity * (coupon[rem] - _REFERENCE_RATE)
                        + params.prepay_seasoning * a / 24.0
                    )
                    u = rng.random(rem.size)
                    dflt = u < p_d
                    prepay = (~dflt) & (u < p_d + p_p)
                    if dflt.any():
                        state[rem[dflt]] = int(DelinquencyState.D30)
                    if prepay.any():
                        state[rem[prepay]] = int(DelinquencyState.PREPAID)
                        prepay_flag[rem[prepay]] = True
                        time_to_prepay[rem[prepay]] = t

            # D30 -> D60 (default) / cure
            d30 = idx[s == int(DelinquencyState.D30)]
            if d30.size:
                u = rng.random(d30.size)
                to_d60 = u < params.roll_30_60
                cure = (u >= params.roll_30_60) & (u < params.roll_30_60 + params.cure_30)
                if to_d60.any():
                    state[d30[to_d60]] = int(DelinquencyState.D60)
                    default_flag[d30[to_d60]] = True
                    time_to_default[d30[to_d60]] = t
                    defaulted_balance[d30[to_d60]] = loan_amount[d30[to_d60]]
                if cure.any():
                    state[d30[cure]] = int(DelinquencyState.CURRENT)

            # D60 -> D90 / cure
            d60 = idx[s == int(DelinquencyState.D60)]
            if d60.size:
                u = rng.random(d60.size)
                to_d90 = u < params.roll_60_90
                cure = (u >= params.roll_60_90) & (u < params.roll_60_90 + params.cure_60)
                if to_d90.any():
                    state[d60[to_d90]] = int(DelinquencyState.D90)
                if cure.any():
                    state[d60[cure]] = int(DelinquencyState.CURRENT)

            # D90 -> RECOVERED after resolution_months
            d90 = idx[s == int(DelinquencyState.D90)]
            if d90.size:
                months_in_d90[d90] += 1
                done = months_in_d90[d90] >= params.resolution_months
                if done.any():
                    state[d90[done]] = int(DelinquencyState.RECOVERED)

        # record every on-book loan's post-transition state (terminal loans recorded once)
        if onbook.any():
            panel_ids.append(loan_ids[onbook])
            panel_months.append(np.full(int(onbook.sum()), t, dtype=int))
            panel_states.append(state[onbook])

    panel = pd.DataFrame({
        "loan_id": np.concatenate(panel_ids) if panel_ids else np.array([], dtype=object),
        "month": np.concatenate(panel_months) if panel_months else np.array([], dtype=int),
        "state": np.concatenate(panel_states) if panel_states else np.array([], dtype=int),
    })

    out = originations.copy()
    out["default_flag"] = default_flag
    out["prepay_flag"] = prepay_flag
    out["time_to_default"] = time_to_default
    out["time_to_prepay"] = time_to_prepay
    out["defaulted_balance"] = defaulted_balance

    return PortfolioData(panel=panel, originations=out)
