# Indian Consumer & SME Credit Risk Model — Design Spec

**Goal:** Build a portfolio-ready credit-risk model for Indian consumer and SME lending that measures **default (PD), loss (EL), and prepayment (CPR)** behavior. Because India has no public loan-level credit data, the model runs on a **synthesized longitudinal loan-level dataset calibrated to real public Indian benchmarks**, then applies a **roll-rate model**, a **logistic-regression PD scorecard**, and a **prepayment (competing-risk) model** on top.

**Status:** Draft for review — 2026-12-20

---

## Intent & Why

A portfolio piece for Daniel Wang demonstrating credit-risk modeling skills for a transition into fintech/quant roles. It mirrors the rigor of his existing `cre-credit-model` / `cre-pd-lgd-calibration` work, but for **retail/SME lending** rather than commercial real estate, and for **India** rather than the US.

Key drivers:
- Build **both consumer and SME** segments, **consumer first**.
- Use **simple, defensible models** (roll rate + logistic regression), not gradient boosting / deep learning.
- Everything reproducible, tested, and honestly labeled (synthetic data is never presented as real).

---

## Goals

1. A tested Python package that **generates a longitudinal (monthly) loan-level dataset** for Indian consumer loans, calibrated to real public aggregate anchors.
2. A **roll-rate model** (Markov delinquency-transition matrix) producing PD and vintage default curves.
3. A **logistic-regression PD scorecard** at origination.
4. A **prepayment model** (competing-risk CPR).
5. A simple **loss** component: `EL = PD × EAD × LGD`, with parameterized (not fully modeled) LGD.
6. **Validation** that the synthetic portfolio reproduces the real anchors.
7. A clear **write-up + runnable demo**.
8. **Extend the same pipeline to SME** with minimal new machinery.

## Non-goals

- No gradient boosting, deep learning, or advanced ML (deliberately simple).
- No full LGD model (no multi-exit / three-component machinery like the CRE work).
- No scoring deployment, API, or real-time infrastructure.
- No attempt to obtain proprietary bureau or bank-level data.
- No stress-testing framework (a light macro overlay is optional, see below).

## Anti-goals (this would be a failure even if it technically works)

- Presenting synthetic data as real Indian loan-level data — must be clearly labeled and every anchor source-documented.
- A synthetic portfolio that does **not** reproduce the real anchors (calibration not validated).
- Over-engineering that obscures the "simple roll rate + logistic" methodology the work is meant to showcase.

---

## Constraints

- **Public Indian data only.** No public loan-level dataset exists (unlike Trepp CMBS for US CRE).
- **Stack:** Python 3.11+, NumPy, pandas, scikit-learn, statsmodels, pytest.
- **Conventions** (match `cre-credit-model`): explicit `rng: np.random.Generator` everywhere (no bare `np.random.*`), a single dataclass hub to avoid circular imports, `src/<pkg>/` layout, `pyproject.toml` with CLI entry points, deterministic tests via fixed seeds.

---

## Approaches Considered

| # | Approach | Trade-off | Decision |
|---|----------|-----------|----------|
| A | **Portfolio-level on real aggregate data** (RBI sectoral GNPA, securitization pool curves) | 100% real India numbers, but "roll rate" and "logistic regression" degrade into portfolio/sector-level abstractions, not the account-level tools a fintech would use. Prepayment anchor exists only at pool level. | Rejected |
| B | **Loan-level on pure synthetic data** | Exercises the exact account-level toolkit, but the data is fabricated with no real grounding — a methodology demo, not a credible calibration. | Rejected |
| C | **Hybrid — synthesized loan-level data calibrated to real anchors** | Full account-level methodology, grounded in real public benchmarks, honestly labeled. Most work, but B is a natural first milestone inside it. | **Chosen** |

The real anchors (below) pin the *aggregate* outcomes — what fraction of loans end up where — while the synthesis supplies the *individual transitions* that the roll-rate and logistic models then estimate from the data.

---

## Segment Definitions

- **Consumer (Phase 1):** unsecured **personal loans** (primary). Optional sub-products — credit card, auto — are out of scope for the first milestone but the synthesis is structured to admit them later.
- **SME (Phase 2):** small-business **term loans**, secured and unsecured. Secured SME is modeled as a **different LGD severity + slower recovery timing** only — no collateral-value simulation — so the Phase 0–5 state machine carries over unchanged.
- **Sequencing:** consumer end-to-end first (Phases 0–5), then SME (Phase 6) reusing the same pipeline with SME-specific anchors.

---

## Architecture & Data Flow

```
┌────────────────────────────────────────────────────────────────────────┐
│  data_repository/                                                       │
│   ├─ anchors/      download + normalize real public benchmarks          │
│   └─ synthesis/    generate longitudinal loan-level panel              │
│                        │                                                │
│                        ▼  (monthly panel + origination table)           │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  models/                                                          │  │
│  │   ├─ roll_rate/     Markov transition matrix → PD, vintage curves │  │
│  │   ├─ pd_model/      logistic scorecard at origination            │  │
│  │   ├─ prepayment/    competing-risk CPR                          │  │
│  │   └─ lgd/           parameterized severity (simple)              │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                        ▼                                                │
│  validation/   anchor reproduction + model diagnostics                 │
│                        ▼                                                │
│  reporting/    write-up (README/markdown) + demo (Streamlit/notebook)  │
└────────────────────────────────────────────────────────────────────────┘
```

Package: `src/indian_credit_model/`, CLI name `icr` (e.g. `icr generate`, `icr calibrate`, `icr run-models`, `icr validate`).

---

## Data Repository

### Real anchors (`data_repository/anchors/`)

Download and cache these real public benchmarks into a normalized, versioned "anchor table" (JSON/CSV) with per-value source labels so every number is auditable. **Acquisition strategy:** automate the machine-readable sources (RBI via the RBIH mirror's CSV/JSON download); hand-curate the PDF-only securitization numbers (ICRA/CRISIL) into a versioned CSV. Raw downloads are **gitignored** (copyrighted PDFs especially); only public-domain RBI data, the normalized anchor table, and the downloader code are committed, with a committed snapshot so tests run offline:

| Anchor | Source | What it pins |
|--------|--------|--------------|
| Retail (consumer) GNPA ratio & credit outstanding | RBI DBIE (sectoral, quarterly) via [RBIH mirror](https://dbie.rbihub.in/) / [Measure of India](https://measure.thisindianlife.today/) | Target 90+ dpd level (severe-default bucket) |
| MSME GNPA ratio & credit outstanding | RBI DBIE (sectoral) | SME target default level |
| Bureau 90+ dpd / delinquency rates | CIBIL / CRIF / Experian "industry insight" reports (if accessible; else literature values, clearly sourced) | Target roll-forward to severe delinquency |
| Securitization collection efficiency / MCR by asset class | [ICRA](https://www.icra.in/Research/ViewResearchReport/report-on-performance-until-march-2026/7002) / [CRISIL](https://www.crisilratings.com/content/dam/crisil/our-analysis/reports/Ratings/documents/2026/03/pool-performance-report-abs-and-mbs-pools-march-2026.pdf) pool performance | Vintage seasoning, prepayment/recovery timing |
| Securitization pool **prepayment rate** (cumulative prepay % by months-on-book) | ICRA / CRISIL / CARE pool performance reports | Prepayment level + seasoning shape |
| Macro series (GDP growth, repo rate) | RBI DBIE | Optional macro overlay |

Anchors are stored as **raw** (as-downloaded) plus a **normalized** table keyed by `(segment, metric, date)`. The normalized table is the single input to calibration.

### Synthesis (`data_repository/synthesis/`)

Generate the longitudinal panel with a **monthly discrete-time competing-risk Markov simulator**. Origination is a **rolling stream** — loans are originated each month across a ~120-month window — so the book reaches a steady state whose GNPA ratio can be compared to the real anchor (a single cohort's GNPA would run off to zero and can't match a stock metric). Vintage default curves are computed per origination cohort.

1. **Origination** — each loan gets an id, segment, sub-product, origination month, amount, tenor, coupon, and risk features (income, DTI, bureau score, employment type, loan purpose). A **latent risk score = logistic function of the features** is computed once at origination.
2. **Monthly transition (from the "current" state)** — a loan either:
   - **rolls to 30 dpd** with monthly hazard `h30(risk_score, seasoning, macro)`,
   - **prepays** (full early payoff) with monthly hazard `hp(rate_incentive, seasoning)`,
   - **matures** at tenor end, or
   - **stays current**.
3. **Delinquency ladder** — states `current → 30 → 60 → 90+` with calibrated roll-forward and **cure** (roll-back) probabilities. **Default is defined as reaching 60+ dpd** — a loan is flagged defaulted at 60 days past due, with the 90+ bucket and write-off as severity gradations within default. The RBI GNPA / bureau 90+ dpd anchor pins the 90+ bucket specifically, and the 60→90 roll rate links it to the 60+ default flag; a recovery is realized after a resolution lag.
4. **Output** — two artifacts:
   - a **wide panel** (`loan_id × month`) of `{state, balance, cumulative_interest}`;
   - a **wide origination table** (`loan_id × features`) with outcomes: `default_flag`, `prepay_flag`, `time_to_default`, `time_to_prepay`, `defaulted_balance`.

The **same single process** produces delinquency paths (for roll-rate), default events (for logistic), and prepayment events (for CPR) — so the three models are consistent views of one dataset.

### Calibration mapping

A documented table maps each synthesis parameter to the real anchor that pins it:

| Synthesis parameter | Real anchor | How |
|---------------------|-------------|-----|
| Steady-state default rate / 90+ dpd | RBI retail GNPA ratio; bureau 90+ dpd | Solve the hazard parameters so the generated portfolio's GNPA/90+ dpd matches the anchor within tolerance |
| Roll-forward / cure probabilities | Bureau bucket transition rates (where published) | Set 30→60→90→default ladder to published roll rates or to literature defaults |
| Prepayment hazard | Securitization pool prepayment rate (cumulative prepay % by months-on-book, e.g. PL pools 20–28% within ~1 year) | Match prepayment level and seasoning shape |
| Recovery (LGD) | Securitization severity where published | Set per-segment LGD parameter |

Calibration is an explicit, tested step (`icr calibrate`) that searches over a small parameter set until the synthetic portfolio matches the anchors.

---

## Model Designs

### Roll-rate model (`models/roll_rate/`)

- Estimate the **empirical Markov transition matrix** from the generated panel, by seasoning cohort and/or risk band. This is the classic bank roll-rate model: the model sees only the data, not the generator.
- **Roll-forward forecasting:** apply the transition matrix to a snapshot to project `current → … → default` balances and losses over a horizon.
- **Outputs:** transition matrices, PD by vintage, vintage default curves, roll-forward loss projections.

### Logistic-regression PD (`models/pd_model/`)

- Train on the origination table: `default_flag ~ features`.
- Standard scorecard flow: optional WOE binning, coefficient estimation, probability calibration (Platt), then a **score → PD mapping**.
- **Outputs:** coefficients/scorecard, AUC, KS, Gini, and a score-to-PD table. The generator adds **observation noise** to features (so the latent risk score is not a deterministic function of the observed features), and validation reports **both in-sample and out-of-time holdout** AUC/KS, honestly labeled — in-sample will be optimistic by construction.

### Prepayment model (`models/prepayment/`)

- Competing-risk CPR: model the monthly prepay hazard against **rate incentive** (coupon vs. current rate) and **seasoning**, optionally risk.
- **Anchor-calibrated:** the prepayment hazard is calibrated to securitization pool prepayment rates (cumulative prepay % by months-on-book) from ICRA/CRISIL/CARE — e.g. personal-loan pools run 20–28% cumulative within ~1 year, and ICRA models annual PL prepayment at 4.8–18%. The recent regulatory shift (floating-rate foreclosure/prepayment charges barred from Jan 2026) is recorded as a forward-looking driver.
- **Outputs:** CPR curves by rate environment, prepayment S-curves, and a joint default-vs-prepay view (competing risks).

### Loss (`models/lgd/`)

- `EL = PD × EAD × LGD`. LGD is a **small parameter set per segment** (a fixed point, or a narrow beta distribution), anchored to securitization severity where available. No full LGD model.

---

## Validation

1. **Anchor reproduction** — the synthetic portfolio's GNPA ratio, 90+ dpd, and collection efficiency must match the real anchors within a **±10% relative tolerance**. Calibration is a **lexicographic multi-objective fit** — hit GNPA first, then 90+ dpd, then collection efficiency — not strict simultaneous feasibility. This gate is what makes the data "calibrated," not fabricated.
2. **Model diagnostics** — AUC/KS for logistic; transition-matrix stability and Markov assumptions for roll-rate; CPR reproduction of the securitization prepayment anchor (level + seasoning shape).
3. **Unit tests** — every module, fixed seeds, deterministic output (per `cre-credit-model` convention).
4. **Honesty labeling** — the write-up and demo state plainly that loan-level data is synthesized and list the anchors it is calibrated to.

---

## Deliverables & Phasing

| Phase | Deliverable | Segment |
|-------|-------------|---------|
| 0 | Package scaffold (`pyproject.toml`, `src/`, `tests/`, dataclass hub, CLI skeleton) | — |
| 1 | Data repository: anchors downloader + consumer synthesis + `icr calibrate` | Consumer |
| 2 | Roll-rate model (PD, vintage curves) | Consumer |
| 3 | Logistic-regression PD scorecard | Consumer |
| 4 | Prepayment model + simple loss | Consumer |
| 5 | Validation + write-up + demo (Streamlit + notebook) | Consumer |
| 6 | Extend pipeline to SME (SME anchors, SME synthesis) | SME |

Optional later: macro-overlay scenario, credit-card / auto sub-products.

---

## What's Left to the Builder

These are implementation details a competent builder can settle without changing the design:

- Exact origination feature list and their marginal distributions (reasonable finance-standard defaults).
- Specific anchor values and dates (pulled at build time from the sources above, then recorded in the anchor table).
- Exact functional forms for the hazard functions (e.g. logistic/exp in the log-hazard, with seasoning as a multiplier).
- Concrete simulation size and horizon (e.g. ~50k loans × 84 months — tunable) and seed scheme.
- CLI command naming, report/demo layout.

---

## Builder Review — Resolutions

The design was reviewed by an independent builder before finalization. Eight planning questions were raised; six are resolved below as design decisions, and two (⚠) are pending your input.

1. **Anchor acquisition — automated vs. manual.** Automate RBI (RBIH mirror CSV/JSON); hand-curate ICRA/CRISIL PDF numbers into a versioned CSV. *(settled)*
2. **Repo visibility & licensing.** **Public repo.** Gitignore copyrighted PDFs (ICRA/CRISIL); commit only public-domain RBI data + normalized anchor table + downloader code. *(resolved)*
3. **Default = 60+ dpd.** Ladder `current → 30 → 60 → 90+ → recovery`; the default flag fires at 60+ dpd (user decision), with 90+ as the most-severe bucket. RBI GNPA / bureau 90+ dpd pin the 90+ bucket; the 60→90 roll rate links it to the 60+ flag. *(settled)*
4. **Rolling origination stream** (~120 months) with a steady-state measurement window for anchor matching; per-cohort vintage curves. *(settled)*
5. **Prepayment anchor.** Found: securitization pool prepayment rates (cumulative prepay % by months-on-book) from ICRA/CRISIL/CARE are a usable anchor, so prepayment is **anchor-calibrated**, not just sanity-checked. *(resolved)*
6. **Calibration tolerance & reconciliation.** ±10% relative; lexicographic priority (GNPA → 90+ dpd → collection efficiency). *(settled)*
7. **SME secured = severity/recovery-timing parameter**, no collateral simulation. *(settled)*
8. **PD validation honesty.** Feature observation noise + out-of-time holdout; report in-sample and out-of-time. *(settled)*

---

## Verification

1. `pytest` passes end-to-end.
2. `icr generate && icr calibrate && icr run-models && icr validate` completes and prints a validation report.
3. The validation report shows the synthetic portfolio reproduces the real anchors within tolerance.
4. The demo runs and the write-up explains methodology + calibration mapping.
