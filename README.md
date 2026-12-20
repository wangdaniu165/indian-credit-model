# Indian Consumer & SME Credit Risk Model

A portfolio-ready credit-risk model for Indian **consumer** (personal loans) and **SME** lending, measuring **default (PD), loss (EL), and prepayment (CPR)**.

> **Honesty label:** India has no public loan-level credit dataset. This model runs on **synthetic loan-level data calibrated to real public benchmarks** — RBI sectoral GNPA ratios, credit-bureau delinquency, and ICRA/CRISIL/CARE securitization pool performance. It is **not** real borrower data, and every anchor is source-labelled.

## Why this approach

Public Indian credit data is aggregate (RBI DBIE sectoral GNPA, securitization pool reports). Classic account-level tools — roll-rate transition matrices and origination scorecards — need longitudinal loan-level data. This project synthesizes that data with a monthly competing-risk Markov simulator whose transition rates are calibrated to the real anchors, then runs the standard toolkit on top.

## Pipeline

```
anchors (real benchmarks)  →  synthesis (rolling-origination Markov portfolio, calibrated)
                                   →  roll-rate (transition matrix → PD / vintage curves)
                                   →  logistic scorecard (PD at origination)
                                   →  prepayment (competing-risk CPR)
                                   →  loss (EL = PD × EAD × LGD)
                                   →  validation (anchor reproduction within ±20%)
```

- **Default** is defined at **60+ days past due**; 90+ dpd is the GNPA-aligned severe bucket.
- **Prepayment** is anchor-calibrated to securitization pool prepay curves (e.g. personal-loan pools 20–28% cumulative within a year; ICRA models 4.8–18% p.a.).

## Install & run

```bash
pip install -e ".[dev]"

icr download-anchors                  # fetch live RBI sectoral GNPA → output/anchors.json
icr generate --n-loans 80000          # synthesize a portfolio → output/
icr calibrate                         # fit synthesis params to anchors → output/params.json
icr run-models                        # fit roll-rate + scorecard + CPR → output/models.json
icr validate                          # anchor-reproduction gate → output/validation.csv
icr report                            # validation write-up → output/report.md

pytest                                # full test suite

streamlit run app.py                  # interactive dashboard
```

## Real anchors (data/anchors_consumer.csv)

| Metric | Value | Source |
|--------|-------|--------|
| Retail GNPA ratio | ~0.96% (live, Jun 2026) | RBI DBIE Report 1221 via RBIH data API |
| Bureau 90+ dpd | ~2% | CIBIL industry report |
| Collection efficiency | ~90% | ICRA pool performance |
| Prepayment CPR (annual) | ~12% | ICRA PL PTC |
| LGD | ~70% | Securitization severity |

## Limitations

- Synthetic data — not a real calibration of Indian borrower risk.
- LGD is parameterized (not modeled); collection efficiency is not part of the automated validation gate (it requires a cash-flow/payment model).
- SME GNPA uses the RBI **Industry** sector (1.48%, live) as a proxy — the public structured API has no dedicated MSME NPA breakdown, and MSME-specific GNPA runs materially higher (~5–8%).
- "Simple" scope: roll-rate Markov + logistic regression, deliberately not gradient boosting.

Sources: RBI DBIE (dbie.rbi.org.in) · ICRA/CRISIL/CARE pool-performance reports · Sa-Dhan / MFIN microfinance reports.
