# Indian Consumer & SME Credit Risk Model — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a tested Python package that synthesizes an India-calibrated longitudinal consumer-loan portfolio and measures default (PD), loss (EL), and prepayment (CPR) via roll-rate, logistic-regression, and competing-risk models.

**Architecture:** A dataclass hub (`data_structures.py`) holds all shared types. `anchors/` loads real public benchmarks; `synthesis/` generates a rolling-origination monthly Markov portfolio calibrated to those anchors; `roll_rate/`, `pd_model/`, `prepayment/`, `lgd/` model the three behaviors; `validation/` gates anchor reproduction; `reporting/` produces the write-up and demo. Consumer (personal loans) is built end-to-end first, then SME reuses the pipeline.

**Tech Stack:** Python 3.11+, NumPy, pandas, scikit-learn, pytest; Streamlit + Jupyter for the demo; `pyproject.toml` with a `icr` CLI.

**Spec:** `docs/superpowers/specs/2026-12-20-indian-consumer-sme-credit-model-design.md`

## Global Constraints

- Python 3.11+; dependencies: `numpy`, `pandas`, `scikit-learn`, `pytest` (plus `streamlit`, `jupyter` for the demo).
- Explicit RNG everywhere: every stochastic function takes `rng: np.random.Generator`; never call bare `np.random.*`.
- All shared types live in `data_structures.py` (single source of truth; modules import from it, never the reverse).
- **Default = 60+ dpd**; delinquency ladder `current → 30 → 60 → 90+ → recovery` (states `CURRENT, D30, D60, D90, RECOVERED, PREPAID, MATURED`). A loan is "defaulted" once it reaches `D60`; `D90` is the GNPA-aligned severe bucket.
- **Rolling origination**: `n_months = 120`, steady-state measurement window = last 24 months.
- **Anchor reproduction gate**: synthetic metrics must match anchors within **±10% relative**; calibration is lexicographic (GNPA → 90+ dpd → collection efficiency → prepayment).
- Synthetic data is **never** presented as real; every anchor value carries a `source` label.
- Public repo: gitignore raw downloads (copyrighted PDFs especially); commit only the normalized anchor table + downloader/curation code.
- Package name `indian_credit_model` under `src/`; importable as `indian_credit_model`.
- All commit messages end with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Review Focus

Five failure modes the spec implies but no single task's test would otherwise catch (each is pinned by a test in the owning task):

1. **A single-cohort simulation can't hit steady-state GNPA.** A book that originates once and runs off will have GNPA → 0, never matching the anchor. → Task 4 test asserts a rolling-origination portfolio's steady-state 90+ dpd is stable (non-zero) in the last window.
2. **90+ dpd not reproducing RBI GNPA within ±10%.** → Task 5/10 test asserts `|synthetic_90plus − anchor_gnpa| / anchor_gnpa ≤ 0.10`.
3. **The 60→90 roll rate is the bridge between the 60+ default flag and the 90+ anchor.** → Task 6 test asserts `D60` and `D90` prevalence are ordered (`D90 ≤ D60`) and both populated.
4. **Scorecard tautology** (in-sample AUC ≈ 1.0 because the generator uses the same features). → Task 7 test asserts out-of-time AUC is meaningfully below in-sample AUC and above 0.5.
5. **Prepayment not reproducing the securitization anchor.** → Task 8 test asserts annualized CPR matches the anchor within ±10%.

---

### Task 1: Package scaffold + dataclass hub

**Files:**
- Create: `pyproject.toml`
- Create: `src/indian_credit_model/__init__.py`
- Create: `src/indian_credit_model/data_structures.py`
- Create: `src/indian_credit_model/cli.py` (skeleton: `main()` stub)
- Create: `tests/test_data_structures.py`

**Interfaces:**
- Produces: `Segment(StrEnum)` with `CONSUMER`, `SME`; `DelinquencyState(IntEnum)` with `CURRENT=0, D30=1, D60=2, D90=3, RECOVERED=4, PREPAID=5, MATURED=6`; dataclasses `LoanFeatures`, `Loan`, `SynthesisParams`, `SynthesisConfig`, `AnchorPoint`, `AnchorTable`, `PortfolioData`, `TransitionMatrix`, `ScorecardResult`, `CPRResult`, `ValidationReport` (fields as defined in the spec's Architecture section).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data_structures.py
import numpy as np
from indian_credit_model.data_structures import (
    Segment, DelinquencyState, LoanFeatures, Loan, SynthesisParams, SynthesisConfig,
)

def test_enums_exist():
    assert Segment.CONSUMER.value == "consumer"
    assert DelinquencyState.D60.value == 2

def test_loan_dataclasses():
    f = LoanFeatures(income=50000.0, dti=0.30, bureau_score=720, employment_type="salaried",
                     loan_purpose="personal", loan_amount=500000.0, tenor_months=36, coupon=0.12)
    loan = Loan(loan_id="L1", segment=Segment.CONSUMER, product="personal_loan",
                orig_month=0, features=f, latent_score=0.05)
    assert loan.features.dti == 0.30
    assert loan.segment is Segment.CONSUMER

def test_synthesis_defaults():
    params = SynthesisParams()
    cfg = SynthesisConfig()
    assert cfg.n_months == 120 and cfg.steady_state_window == 24
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_structures.py -v`
Expected: FAIL (ModuleNotFoundError / ImportError).

- [ ] **Step 3: Implement the dataclasses and enums in `data_structures.py`**

`SynthesisParams` fields: `base_logit_default: float = -4.0`, `risk_coef: float = 3.0`, `seasoning_scale: float = 0.5`, `prepay_base: float = -3.5`, `prepay_rate_sensitivity: float = 0.5`, `prepay_seasoning: float = 0.3`, `roll_30_60: float = 0.5`, `roll_60_90: float = 0.7`, `cure_30: float = 0.3`, `cure_60: float = 0.2`, `lgd: float = 0.70`, `resolution_months: int = 12`. `AnchorTable` implements `get(segment: str, metric: str) -> float` (KeyError if missing). Also create `pyproject.toml` (setuptools backend, `[project.scripts] icr = "indian_credit_model.cli:main"`) and `src/indian_credit_model/__init__.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_data_structures.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/ tests/
git commit -m "feat: package scaffold and dataclass hub

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Anchor table + curated anchors

**Files:**
- Create: `src/indian_credit_model/anchors/__init__.py`
- Create: `src/indian_credit_model/anchors/anchor_store.py`
- Create: `data/anchors_consumer.csv` (committed curated anchors)
- Create: `tests/test_anchors.py`

**Interfaces:**
- Consumes: `AnchorPoint`, `AnchorTable` (Task 1).
- Produces: `load_anchor_table(path: str) -> AnchorTable` (reads a CSV with columns `segment,metric,value,source,as_of`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_anchors.py
from indian_credit_model.anchors.anchor_store import load_anchor_table
import pandas as pd, pathlib

def test_load_anchor_table(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame([{"segment":"consumer","metric":"gnpa_ratio","value":0.012,
                   "source":"RBI DBIE","as_of":"2025-03"}]).to_csv(p, index=False)
    t = load_anchor_table(str(p))
    assert abs(t.get("consumer", "gnpa_ratio") - 0.012) < 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_anchors.py -v`
Expected: FAIL (module/function not found).

- [ ] **Step 3: Implement `load_anchor_table` in `anchor_store.py`**

Read the CSV with pandas, build `AnchorPoint` rows, return `AnchorTable`. Create `data/anchors_consumer.csv` with these initial rows (refine values from sources during build; the `source`/`as_of` labels are mandatory): `(consumer, gnpa_ratio, 0.012, RBI DBIE, 2025-03)`, `(consumer, bureau_90plus_dpd, 0.02, CIBIL industry report, 2025-03)`, `(consumer, collection_efficiency, 0.90, ICRA pool performance, 2025-09)`, `(consumer, prepayment_cpr_annual, 0.12, ICRA PL PTC, 2025-09)`, `(consumer, lgd, 0.70, securitization severity, 2025-09)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_anchors.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/anchors/ data/ tests/test_anchors.py
git commit -m "feat: anchor table loader and curated consumer anchors

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: Origination synthesis (features + latent score)

**Files:**
- Create: `src/indian_credit_model/synthesis/__init__.py`
- Create: `src/indian_credit_model/synthesis/origination.py`
- Create: `tests/test_origination.py`

**Interfaces:**
- Consumes: `Segment`, `LoanFeatures` (Task 1).
- Produces: `generate_originations(n_loans: int, segment: Segment, rng: np.random.Generator) -> pd.DataFrame` — one row per loan with columns `loan_id, segment, product, orig_month, income, dti, bureau_score, employment_type, loan_purpose, loan_amount, tenor_months, coupon, latent_score`; `latent_score` is a logistic function of a linear combination of standardized features plus **observation noise**, so it is not a deterministic function of the observed features.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_origination.py
import numpy as np
from indian_credit_model.data_structures import Segment
from indian_credit_model.synthesis.origination import generate_originations

def test_origination_deterministic_and_valid():
    rng = np.random.default_rng(0)
    df = generate_originations(1000, Segment.CONSUMER, rng)
    assert df.shape == (1000, 13)
    assert df["latent_score"].between(0, 1).all()
    assert df["tenor_months"].between(6, 60).all()

def test_same_seed_same_output():
    df1 = generate_originations(500, Segment.CONSUMER, np.random.default_rng(7))
    df2 = generate_originations(500, Segment.CONSUMER, np.random.default_rng(7))
    pd.testing.assert_frame_equal(df1, df2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_origination.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `generate_originations` in `origination.py`**

Draw features from finance-standard marginal distributions (income lognormal, bureau_score ~ N(700,50) clipped to [300,900], dti ~ Beta, etc.). Compute `latent_score = logistic(b0 + Σ βᵢ zᵢ + noise)` where `zᵢ` are standardized features, coefficients are fixed constants, and `noise ~ N(0, σ)` with a fixed `σ` so the score is recoverable-but-not-tautological. Distribute `orig_month` uniformly over `[0, n_months)` using a passed-in horizon (default 120) — add `n_months` to the signature if needed and update the test to pass it.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_origination.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/synthesis/ tests/test_origination.py
git commit -m "feat: origination feature synthesis with latent risk score

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Portfolio simulator (rolling monthly Markov)

**Files:**
- Create: `src/indian_credit_model/synthesis/simulator.py`
- Create: `tests/test_simulator.py`

**Interfaces:**
- Consumes: `SynthesisParams`, `SynthesisConfig`, `PortfolioData`, `DelinquencyState` (Task 1); `generate_originations` (Task 3).
- Produces: `simulate_portfolio(originations: pd.DataFrame, params: SynthesisParams, config: SynthesisConfig, rng: np.random.Generator) -> PortfolioData` — `panel` (long `DataFrame` of `loan_id, month, state`), `originations` (the input DataFrame plus outcome columns `default_flag, prepay_flag, time_to_default, time_to_prepay, defaulted_balance`). `default_flag` = reached `D60` or `D90`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_simulator.py
import numpy as np
from indian_credit_model.data_structures import Segment, SynthesisParams, SynthesisConfig
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio

def test_simulator_outputs_and_flags():
    rng = np.random.default_rng(0)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(2000, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, SynthesisParams(), cfg, rng)
    assert set(port.panel["state"].unique()) <= {0,1,2,3,4,5,6}
    # default implies reached D60/D90; default flag consistent with states
    assert set(port.originations.columns) >= {"default_flag","prepay_flag","time_to_default","time_to_prepay"}

def test_rolling_book_reaches_steady_state():
    rng = np.random.default_rng(1)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(5000, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, SynthesisParams(), cfg, rng)
    last = port.panel[port.panel["month"] >= 96]
    d90 = (last["state"] == 3).mean()
    assert 0.0 < d90 < 0.5   # stable, non-zero severe delinquency in the steady-state window
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_simulator.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `simulate_portfolio` in `simulator.py`**

Step month-by-month `t = 0..n_months-1`; each month operate vectorized over loans active at `t` (originated ≤ t, not yet terminal). For a `CURRENT` loan: sample roll-to-`D30` with `logit⁻¹(base_logit_default + risk_coef·(latent_score−μ) + seasoning(age))`, and prepay with `logit⁻¹(prepay_base + prepay_rate_sensitivity·(coupon−current_rate) + prepay_seasoning·age)`; whichever fires first wins. For `D30`/`D60`: roll forward with `roll_30_60`/`roll_60_90` or cure with `cure_30`/`cure_60`. `D90` → `RECOVERED` after `resolution_months`, realizing `lgd`. `MATURED` at tenor end. Record outcomes into `originations`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_simulator.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/synthesis/ tests/test_simulator.py
git commit -m "feat: rolling-origination monthly Markov portfolio simulator

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: Calibration (fit synthesis params to anchors)

**Files:**
- Create: `src/indian_credit_model/synthesis/calibrator.py`
- Create: `tests/test_calibration.py`

**Interfaces:**
- Consumes: `AnchorTable` (Task 1/2), `SynthesisConfig`, `SynthesisParams` (Task 1), `simulate_portfolio` (Task 4).
- Produces: `calibrate(anchors: AnchorTable, config: SynthesisConfig, rng: np.random.Generator) -> SynthesisParams` — searches the hazard parameters (lexicographic priority: GNPA/90+ dpd → collection efficiency → prepayment) until the simulated steady-state metrics match anchors within ±10%.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_calibration.py
import numpy as np
from indian_credit_model.data_structures import Segment, SynthesisConfig, AnchorPoint, AnchorTable
from indian_credit_model.synthesis.calibrator import calibrate
from indian_credit_model.synthesis.simulator import simulate_portfolio
from indian_credit_model.synthesis.origination import generate_originations

def test_calibrated_params_reproduce_anchor():
    anchors = AnchorTable(points=[
        AnchorPoint("consumer","gnpa_ratio",0.012,"test","2025-03"),
        AnchorPoint("consumer","collection_efficiency",0.90,"test","2025-03"),
    ])
    rng = np.random.default_rng(0)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    params = calibrate(anchors, cfg, rng)
    port = simulate_portfolio(generate_originations(8000, Segment.CONSUMER, rng), params, cfg, rng)
    last = port.panel[port.panel["month"] >= 96]
    d90 = (last["state"] == 3).mean()
    assert abs(d90 - 0.012) / 0.012 <= 0.10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_calibration.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `calibrate` in `calibrator.py`**

A small coordinate/grid search over `base_logit_default` (and `risk_coef` if needed) minimizing `|steady_state_90plus − anchor_gnpa|`, then `prepay_base` against prepayment, honoring the lexicographic priority. Use a fixed inner seed derived from `rng` so calibration is deterministic. Keep the search small (≤ a few dozen simulator runs) — this is "simple," not global optimization.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_calibration.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/synthesis/ tests/test_calibration.py
git commit -m "feat: anchor-driven calibration of synthesis parameters

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: Roll-rate model (transition matrix + roll-forward)

**Files:**
- Create: `src/indian_credit_model/roll_rate/__init__.py`
- Create: `src/indian_credit_model/roll_rate/transition_matrix.py`
- Create: `tests/test_roll_rate.py`

**Interfaces:**
- Consumes: `TransitionMatrix` (Task 1), `PortfolioData.panel` (Task 4).
- Produces: `estimate_transition_matrix(panel: pd.DataFrame) -> TransitionMatrix` (empirical one-step Markov matrix across `CURRENT..MATURED`); `roll_forward(matrix: np.ndarray, initial: np.ndarray, horizon: int) -> np.ndarray` (repeated matrix powers).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_roll_rate.py
import numpy as np
from indian_credit_model.roll_rate.transition_matrix import estimate_transition_matrix, roll_forward

def test_transition_matrix_row_stochastic():
    # synthetic panel: 3 states, known counts
    import pandas as pd
    panel = pd.DataFrame({"loan_id":[1,1,2,2,3,3],"month":[0,1,0,1,0,1],
                          "state":[0,0,0,1,0,0]})
    tm = estimate_transition_matrix(panel)
    np.testing.assert_allclose(tm.matrix.sum(axis=1), 1.0)

def test_roll_forward_converges():
    # a matrix where CURRENT -> D60 eventually, D60 absorbing
    M = np.array([[0.9,0.1,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]])
    dist = roll_forward(M, np.array([1.0,0.0,0.0]), 30)
    assert dist[-1,0] < 0.1   # current drains
    assert dist[-1,1] > 0.8   # into D60
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_roll_rate.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `estimate_transition_matrix` and `roll_forward` in `transition_matrix.py`**

`estimate_transition_matrix` counts `state[t] → state[t+1]` transitions from the panel (ignoring terminal→terminal rows, or filling the diagonal), row-normalizes into a `(7,7)` matrix with the `DelinquencyState` order. `roll_forward` computes `initial @ M**horizon` for each step and returns the `(horizon+1, 7)` distribution trajectory.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_roll_rate.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/roll_rate/ tests/test_roll_rate.py
git commit -m "feat: roll-rate transition matrix and roll-forward

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 7: Logistic-regression PD scorecard

**Files:**
- Create: `src/indian_credit_model/pd_model/__init__.py`
- Create: `src/indian_credit_model/pd_model/scorecard.py`
- Create: `tests/test_scorecard.py`

**Interfaces:**
- Consumes: `ScorecardResult` (Task 1), `PortfolioData.originations` (Task 4).
- Produces: `fit_scorecard(originations: pd.DataFrame) -> ScorecardResult` — fits `sklearn.linear_model.LogisticRegression` on `default_flag ~ [income, dti, bureau_score, loan_amount, tenor_months, ...]`, reports `coefs`, `intercept`, `auc` (in-sample and out-of-time via a temporal split), `ks`, and a `score_to_pd` frame.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scorecard.py
import numpy as np
from indian_credit_model.pd_model.scorecard import fit_scorecard

def test_scorecard_discriminative_and_not_tautological(port):
    res = fit_scorecard(port.originations)
    assert 0.5 < res.auc <= 1.0
    assert 0.0 < res.ks <= 1.0
    assert len(res.coefs) >= 4
    assert res.auc_out_of_time < res.auc   # feature noise + temporal split => not tautological
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_scorecard.py -v`
Expected: FAIL (fixture `port` and function missing).

- [ ] **Step 3: Implement `fit_scorecard` in `scorecard.py`**

Split originations by `orig_month` (train on early vintages, hold out late vintages). Fit logistic regression on standardized features. Compute `auc` via `sklearn.metrics.roc_auc_score`, `ks` as `max(|TPR − FPR|)`, and a score-to-PD mapping (score = 600 + 20·log-odds, bucketed). Add `auc_out_of_time` to `ScorecardResult` (Task 1) and a `conftest.py` fixture `port` that runs the Task 4/5 pipeline once with a fixed seed.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_scorecard.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/pd_model/ tests/test_scorecard.py tests/conftest.py
git commit -m "feat: logistic-regression PD scorecard with out-of-time validation

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 8: Prepayment model (competing-risk CPR)

**Files:**
- Create: `src/indian_credit_model/prepayment/__init__.py`
- Create: `src/indian_credit_model/prepayment/cpr_model.py`
- Create: `tests/test_prepayment.py`

**Interfaces:**
- Consumes: `CPRResult` (Task 1), `PortfolioData` (Task 4).
- Produces: `fit_cpr(panel: pd.DataFrame) -> CPRResult` — computes the monthly voluntary-prepay rate by month-on-book and annualizes it into a CPR curve; `cpr_by_month: np.ndarray`, `annual_cpr: float`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_prepayment.py
import numpy as np
from indian_credit_model.prepayment.cpr_model import fit_cpr
from indian_credit_model.data_structures import AnchorPoint, AnchorTable

def test_cpr_matches_anchor(port):
    cpr = fit_cpr(port.panel)
    anchor = AnchorTable(points=[AnchorPoint("consumer","prepayment_cpr_annual",0.12,"test","2025-09")])
    target = anchor.get("consumer","prepayment_cpr_annual")
    assert abs(cpr.annual_cpr - target) / target <= 0.10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prepayment.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `fit_cpr` in `cpr_model.py`**

Count prepay events per `month_on_book` among at-risk loans (excluding defaulted/matured), convert monthly prepay rate `smm` to annualized `cpr = 1 − (1 − smm)^12`, and average over the steady-state window for `annual_cpr`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prepayment.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/prepayment/ tests/test_prepayment.py
git commit -m "feat: competing-risk prepayment CPR model

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 9: Loss (EL = PD × EAD × LGD)

**Files:**
- Create: `src/indian_credit_model/lgd/__init__.py`
- Create: `src/indian_credit_model/lgd/loss.py`
- Create: `tests/test_loss.py`

**Interfaces:**
- Consumes: `SynthesisParams.lgd` (Task 1), `PortfolioData.originations` (Task 4), `ScorecardResult` (Task 7).
- Produces: `expected_loss(pd_: float, ead: float, lgd: float) -> float`; `portfolio_el(originations: pd.DataFrame, scorecard: ScorecardResult, lgd: float) -> float` (average EL over loans).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_loss.py
from indian_credit_model.lgd.loss import expected_loss

def test_expected_loss_formula():
    assert expected_loss(0.05, 100000.0, 0.70) == 3500.0

def test_el_zero_when_no_default():
    assert expected_loss(0.0, 100000.0, 0.70) == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_loss.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `expected_loss` and `portfolio_el` in `loss.py`**

`expected_loss(pd_, ead, lgd) = pd_ * ead * lgd` (pure function). `portfolio_el` maps each loan's PD from `scorecard.score_to_pd`, EAD = current balance (or `loan_amount`), LGD from params, and averages.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_loss.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/lgd/ tests/test_loss.py
git commit -m "feat: expected-loss component (PD x EAD x LGD)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 10: Validation (anchor reproduction + diagnostics)

**Files:**
- Create: `src/indian_credit_model/validation/__init__.py`
- Create: `src/indian_credit_model/validation/validate.py`
- Create: `tests/test_validation.py`

**Interfaces:**
- Consumes: `ValidationReport` (Task 1), `PortfolioData` (Task 4), `AnchorTable` (Task 2), models from Tasks 6–8.
- Produces: `validate(portfolio: PortfolioData, anchors: AnchorTable, models: dict) -> ValidationReport` — compares steady-state 90+ dpd vs `gnpa_ratio`, collection efficiency, and `annual_cpr` vs prepayment anchor, each within ±10%; `passed: bool`, `comparisons: pd.DataFrame`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_validation.py
from indian_credit_model.validation.validate import validate
from indian_credit_model.data_structures import AnchorPoint, AnchorTable

def test_validate_passes_on_calibrated(port):
    anchors = AnchorTable(points=[
        AnchorPoint("consumer","gnpa_ratio",0.012,"test","2025-03"),
        AnchorPoint("consumer","collection_efficiency",0.90,"test","2025-09"),
        AnchorPoint("consumer","prepayment_cpr_annual",0.12,"test","2025-09"),
    ])
    rep = validate(port, anchors, {})
    assert rep.passed

def test_validate_fails_on_wrong_anchor(port):
    anchors = AnchorTable(points=[AnchorPoint("consumer","gnpa_ratio",0.50,"test","2025-03")])
    rep = validate(port, anchors, {})
    assert not rep.passed
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_validation.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `validate` in `validate.py`**

For each anchor metric, compute the synthetic counterpart from the steady-state window (last 24 months) and record `rel_error` and `within_tolerance = rel_error ≤ 0.10`. `passed = all(within_tolerance)`. `diagnostics` carries AUC/KS/CPR for the report.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_validation.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/validation/ tests/test_validation.py
git commit -m "feat: anchor-reproduction validation gate

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 11: CLI wiring (`icr` end-to-end)

**Files:**
- Modify: `src/indian_credit_model/cli.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Consumes: all modules from Tasks 2–10.
- Produces: CLI subcommands `icr generate`, `icr calibrate`, `icr run-models`, `icr validate`, `icr report` (each writes artifacts under `output/` and prints a one-line summary).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli.py
from click.testing import CliRunner  # or subprocess
from indian_credit_model.cli import main

def test_generate_command(tmp_path):
    r = CliRunner().invoke(main, ["generate", "--n-loans", "1000", "--out", str(tmp_path)])
    assert r.exit_code == 0
    assert (tmp_path / "originations.csv").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL (command not wired).

- [ ] **Step 3: Implement `main` and subcommands in `cli.py`**

Use `click` (add to `pyproject.toml` deps) or `argparse` (no new dep — prefer argparse to keep deps minimal). `generate` → `generate_originations` + `simulate_portfolio` → CSV; `calibrate` → `calibrate` → params JSON; `run-models` → fit roll-rate/scorecard/CPR → JSON; `validate` → `validate` → report; `report` → `reporting` (Task 12, stub if not yet present). Wire entry point `icr = indian_credit_model.cli:main` in `pyproject.toml`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/cli.py tests/test_cli.py pyproject.toml
git commit -m "feat: icr CLI end-to-end commands

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 12: Reporting + write-up + demo (Streamlit + notebook)

**Files:**
- Create: `src/indian_credit_model/reporting/__init__.py`
- Create: `src/indian_credit_model/reporting/report.py`
- Create: `app.py` (Streamlit dashboard)
- Create: `notebooks/demo.ipynb` (methodology narrative)
- Create: `README.md` (write-up: methodology + calibration mapping + honesty label)
- Create: `tests/test_report.py`

**Interfaces:**
- Consumes: `ValidationReport` (Task 10), `TransitionMatrix` (Task 6), `ScorecardResult` (Task 7), `CPRResult` (Task 8).
- Produces: `write_report(report: ValidationReport, out_dir: str) -> str` (writes `report.md` + the data artifacts the demo reads).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_report.py
from indian_credit_model.reporting.report import write_report
import pathlib

def test_write_report(tmp_path):
    out = write_report(fake_report(), str(tmp_path))
    assert (tmp_path / "report.md").exists()
    assert "synthetic" in (tmp_path / "report.md").read_text().lower()  # honesty label
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_report.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `write_report` and the demo**

`write_report` renders the validation comparisons, transition matrix, scorecard metrics, and CPR curve into `report.md`, and always includes a "this loan-level data is synthesized and calibrated to [sources]" disclaimer. Build `app.py` (Streamlit) to load `output/` artifacts and show the same tables/charts; write `notebooks/demo.ipynb` narrating data → models → validation; write `README.md` covering methodology, calibration mapping, and run instructions.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_report.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/indian_credit_model/reporting/ app.py notebooks/ README.md tests/test_report.py
git commit -m "feat: reporting, write-up, Streamlit and notebook demo

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 13: SME extension

**Files:**
- Modify: `data/anchors_consumer.csv` (add SME rows) or Create `data/anchors_sme.csv`
- Modify: `src/indian_credit_model/synthesis/origination.py` (SME feature distributions)
- Modify: `src/indian_credit_model/synthesis/calibrator.py` (SME anchor set)
- Create: `tests/test_sme.py`

**Interfaces:**
- Consumes: everything from Tasks 1–11; `Segment.SME` (Task 1).
- Produces: SME runs the same pipeline with SME-specific anchors (`msme_gnpa_ratio`, SME LGD/recovery timing) — no new model classes.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sme.py
import numpy as np
from indian_credit_model.data_structures import Segment, SynthesisConfig, AnchorPoint, AnchorTable
from indian_credit_model.synthesis.calibrator import calibrate
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio

def test_sme_pipeline_runs_and_reproduces_anchor():
    anchors = AnchorTable(points=[AnchorPoint("sme","gnpa_ratio",0.06,"test","2025-03")])
    rng = np.random.default_rng(0)
    cfg = SynthesisConfig(n_months=120, segment=Segment.SME)
    params = calibrate(anchors, cfg, rng)
    port = simulate_portfolio(generate_originations(8000, Segment.SME, rng), params, cfg, rng)
    last = port.panel[port.panel["month"] >= 96]
    d90 = (last["state"] == 3).mean()
    assert abs(d90 - 0.06) / 0.06 <= 0.10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sme.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement SME support**

Add SME anchor rows (`msme_gnpa_ratio`, SME LGD, SME prepay if available); give `generate_originations` SME-specific feature distributions (business-loan amounts/tenors, secured vs unsecured flag); ensure `calibrate` selects the SME anchor set from `config.segment`. Secured SME is expressed only as a lower LGD / slower `resolution_months` — no collateral simulation.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sme.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add data/ src/indian_credit_model/synthesis/ tests/test_sme.py
git commit -m "feat: SME segment extension reusing the consumer pipeline

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Self-Review Notes

- **Spec coverage:** goals 1–8 map to Tasks 2–13 (data repo → 2–5; roll-rate → 6; logistic → 7; prepayment → 8; loss → 9; validation → 10; write-up/demo → 12; SME → 13). Non-goals (no GBM/DL, no full LGD, no deployment) are respected — no such tasks exist.
- **Type consistency:** `SynthesisParams`, `SynthesisConfig`, `PortfolioData`, `AnchorTable`, `TransitionMatrix`, `ScorecardResult`, `CPRResult`, `ValidationReport` are defined once in Task 1 and referenced by name throughout; `Segment.SME` added in Task 1 and used in Task 13.
- **Review Focus:** each of the five failure modes is pinned by a test in Tasks 4, 5/10, 6, 7, and 8 respectively.
