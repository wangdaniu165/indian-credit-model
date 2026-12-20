"""Dataclass hub — single source of truth for all shared types.

Every module imports its types from here; this module imports from no
other module in the package (prevents circular imports).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum

import numpy as np
import pandas as pd


class Segment(StrEnum):
    CONSUMER = "consumer"
    SME = "sme"


class DelinquencyState(IntEnum):
    CURRENT = 0
    D30 = 1
    D60 = 2
    D90 = 3
    RECOVERED = 4
    PREPAID = 5
    MATURED = 6


@dataclass(frozen=True)
class LoanFeatures:
    income: float
    dti: float
    bureau_score: int
    employment_type: str
    loan_purpose: str
    loan_amount: float
    tenor_months: int
    coupon: float


@dataclass
class Loan:
    loan_id: str
    segment: Segment
    product: str
    orig_month: int
    features: LoanFeatures
    latent_score: float


@dataclass
class SynthesisParams:
    base_logit_default: float = -4.0
    risk_coef: float = 3.0
    seasoning_scale: float = 0.5
    prepay_base: float = -3.5
    prepay_rate_sensitivity: float = 0.5
    prepay_seasoning: float = 0.3
    roll_30_60: float = 0.5
    roll_60_90: float = 0.7
    cure_30: float = 0.3
    cure_60: float = 0.2
    lgd: float = 0.70
    resolution_months: int = 12


@dataclass
class SynthesisConfig:
    n_months: int = 120
    steady_state_window: int = 24
    segment: Segment = Segment.CONSUMER
    seed: int = 42


@dataclass(frozen=True)
class AnchorPoint:
    segment: str
    metric: str
    value: float
    source: str
    as_of: str


@dataclass
class AnchorTable:
    points: list[AnchorPoint] = field(default_factory=list)

    def get(self, segment: str, metric: str) -> float:
        for p in self.points:
            if p.segment == segment and p.metric == metric:
                return p.value
        raise KeyError(f"anchor not found: ({segment!r}, {metric!r})")


@dataclass
class PortfolioData:
    panel: pd.DataFrame
    originations: pd.DataFrame


@dataclass
class TransitionMatrix:
    matrix: np.ndarray
    states: list[str]


@dataclass
class ScorecardResult:
    coefs: dict[str, float]
    intercept: float
    auc: float
    ks: float
    score_to_pd: pd.DataFrame
    auc_out_of_time: float = float("nan")


@dataclass
class CPRResult:
    cpr_by_month: np.ndarray
    annual_cpr: float


@dataclass
class ValidationReport:
    comparisons: pd.DataFrame
    passed: bool
    diagnostics: dict
