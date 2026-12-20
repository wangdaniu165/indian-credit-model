"""Calibrate synthesis parameters to reproduce the real anchors.

Lexicographic: first fit `base_logit_default` to the GNPA anchor, then
`prepay_base` to the prepayment-CPR anchor. Both legs use a deterministic
bisection over a fixed-seed portfolio, so the result is reproducible.
"""
import numpy as np

from indian_credit_model.data_structures import AnchorTable, SynthesisConfig, SynthesisParams
from indian_credit_model.prepayment.cpr_model import fit_cpr
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio

_N_CAL = 50000
_BISECT_ITERS = 10


def _sim(params: SynthesisParams, config: SynthesisConfig, seed: int, n_loans: int):
    rng = np.random.default_rng(seed)
    orig = generate_originations(n_loans, config.segment, rng)
    return simulate_portfolio(orig, params, config, rng)


def _steady_state_d90(panel) -> float:
    window = panel["month"] >= (int(panel["month"].max()) - 23)
    return float((panel.loc[window, "state"] == 3).mean())


def _try_get(anchors: AnchorTable, segment: str, metric: str):
    try:
        return anchors.get(segment, metric)
    except KeyError:
        return None


def calibrate(anchors: AnchorTable, config: SynthesisConfig, rng: np.random.Generator) -> SynthesisParams:
    seed = int(rng.integers(0, 2**31 - 1))
    segment = config.segment.value
    params = SynthesisParams()

    gnpa = _try_get(anchors, segment, "gnpa_ratio")
    if gnpa is not None:
        lo, hi = -8.0, -2.5
        for _ in range(_BISECT_ITERS):
            mid = (lo + hi) / 2.0
            d90 = _steady_state_d90(_sim(SynthesisParams(base_logit_default=mid), config, seed, _N_CAL).panel)
            if d90 < gnpa:
                lo = mid
            else:
                hi = mid
        params.base_logit_default = (lo + hi) / 2.0

    cpr = _try_get(anchors, segment, "prepayment_cpr_annual")
    if cpr is not None:
        lo, hi = -8.0, -1.0
        for _ in range(_BISECT_ITERS):
            mid = (lo + hi) / 2.0
            p = SynthesisParams(base_logit_default=params.base_logit_default, prepay_base=mid)
            est = fit_cpr(_sim(p, config, seed, _N_CAL).panel).annual_cpr
            if est < cpr:
                lo = mid
            else:
                hi = mid
        params.prepay_base = (lo + hi) / 2.0

    return params
