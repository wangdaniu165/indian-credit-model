"""Calibrate synthesis parameters to reproduce the real anchors.

The steady-state 90+ dpd rate is monotonic in `base_logit_default`, so a
deterministic bisection (fixed seed) finds the value that reproduces the
GNPA anchor. Deterministic: the seed is drawn once from the caller's rng.
"""
import numpy as np

from indian_credit_model.data_structures import AnchorTable, SynthesisConfig, SynthesisParams
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio

_N_CAL = 25000
_BISECT_ITERS = 10


def _steady_state_d90(params: SynthesisParams, config: SynthesisConfig, seed: int, n_loans: int) -> float:
    rng = np.random.default_rng(seed)
    orig = generate_originations(n_loans, config.segment, rng)
    port = simulate_portfolio(orig, params, config, rng)
    window = port.panel["month"] >= (config.n_months - config.steady_state_window)
    return float((port.panel.loc[window, "state"] == 3).mean())


def calibrate(anchors: AnchorTable, config: SynthesisConfig, rng: np.random.Generator) -> SynthesisParams:
    seed = int(rng.integers(0, 2**31 - 1))
    target = anchors.get(config.segment.value, "gnpa_ratio")

    lo, hi = -8.0, -2.5
    for _ in range(_BISECT_ITERS):
        mid = (lo + hi) / 2.0
        d90 = _steady_state_d90(SynthesisParams(base_logit_default=mid), config, seed, _N_CAL)
        if d90 < target:
            lo = mid
        else:
            hi = mid
    return SynthesisParams(base_logit_default=(lo + hi) / 2.0)
