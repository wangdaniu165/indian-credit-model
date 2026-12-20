"""Generate loan originations: features plus a latent default-risk score."""
import numpy as np
import pandas as pd

from indian_credit_model.data_structures import Segment


def generate_originations(n_loans: int, segment: Segment, rng: np.random.Generator,
                          n_months: int = 120) -> pd.DataFrame:
    seg = segment.value if isinstance(segment, Segment) else str(segment)

    if seg == "sme":
        product = "business_loan"
        income = rng.lognormal(mean=np.log(1_500_000.0), sigma=0.8, size=n_loans)
        dti = rng.beta(3.0, 7.0, size=n_loans)
        bureau_score = np.clip(rng.normal(680.0, 60.0, n_loans), 300, 900).astype(int)
        employment_type = "business"
        loan_purpose = "working_capital"
        loan_amount = rng.lognormal(mean=np.log(2_000_000.0), sigma=0.8, size=n_loans)
        tenor_months = rng.integers(12, 61, size=n_loans)
        coupon = rng.uniform(0.12, 0.22, size=n_loans)
    else:
        product = "personal_loan"
        income = rng.lognormal(mean=np.log(50000.0), sigma=0.5, size=n_loans)
        dti = rng.beta(2.0, 6.0, size=n_loans)
        bureau_score = np.clip(rng.normal(700.0, 50.0, n_loans), 300, 900).astype(int)
        employment_type = rng.choice(["salaried", "self_employed", "contract", "business"], size=n_loans)
        loan_purpose = rng.choice(["personal", "consumer_durable", "travel", "medical", "education"], size=n_loans)
        loan_amount = rng.lognormal(mean=np.log(300000.0), sigma=0.6, size=n_loans)
        tenor_months = rng.integers(6, 61, size=n_loans)
        coupon = rng.uniform(0.10, 0.20, size=n_loans)

    log_income = np.log(income)
    z_income = (log_income - log_income.mean()) / log_income.std()
    z_dti = (dti - dti.mean()) / dti.std()
    z_bureau = (bureau_score - 700.0) / 50.0
    logit = -2.5 - 2.0 * z_income + 1.5 * z_dti - 1.2 * z_bureau + rng.normal(0.0, 0.5, size=n_loans)
    latent_score = 1.0 / (1.0 + np.exp(-logit))

    return pd.DataFrame({
        "loan_id": [f"L{i}" for i in range(n_loans)],
        "segment": seg,
        "product": product,
        "orig_month": rng.integers(0, n_months, size=n_loans),
        "income": income,
        "dti": dti,
        "bureau_score": bureau_score,
        "employment_type": employment_type,
        "loan_purpose": loan_purpose,
        "loan_amount": loan_amount,
        "tenor_months": tenor_months,
        "coupon": coupon,
        "latent_score": latent_score,
    })
