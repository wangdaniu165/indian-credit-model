# Public Data Availability & Stratification — Indian Consumer/SME Credit

A reference on what public data exists for modeling Indian consumer/SME credit
risk, how it is stratified, and what that means for what the model can and
cannot calibrate.

## Data availability

### Tier 1 — structured API (machine-downloadable; what the model uses)

| Source | Data | Stratification | Frequency |
|--------|------|----------------|-----------|
| RBI DBIE "Major Sectoral" (Report 1221) | sectoral **GNPA** + advances | sector × bank-group × quarter | quarterly |
| RBI DBIE bank-wise GNPA (`r336`/`r986`) | bank-level GNPA | bank × year | annual |
| RBI DBIE credit-by-size (`r947`/`r1085`) | advances by credit limit | ticket-size × time | quarterly/annual |
| RBI DBIE priority-sector / co-op banks | advances & NPA | bank-type × year | annual |

Downloaded via the [RBIH DBIE data API](https://data-api.dbie.rbihub.in) —
see `src/indian_credit_model/anchors/rbi_fetcher.py` and `icr download-anchors`.
The committed series `data/rbi_sectoral_gnpa.csv` is the "All Scheduled
Commercial Banks" aggregate of the Major Sectoral tab: 50 quarters × 10
sectoral GNPA columns (2014 → present).

### Tier 2 — PDF / gated (real, but not programmatic)

| Source | Data | Stratification |
|--------|------|----------------|
| Securitization pool reports (ICRA/CRISIL/CARE) | collection efficiency, 90+ dpd, prepayment | **asset-class × vintage (months-on-book)** |
| Credit bureau (CIBIL/CRIF/Experian) | delinquency by score | **credit-score band × product × geography** |
| Microfinance (Sa-Dhan/MFIN) | PAR 30/60/90/180+ | state × quarter |

### Not available at all

- Loan-level credit data (no India equivalent of US GSE / HMDA files).
- MSME-specific NPA (the structured API only has aggregate "Industry").
- LTV / DTI / income at account level.

## Data stratification — dimensions the data can be sliced by

| Dimension | Where | Availability |
|-----------|-------|--------------|
| **Sector** | RBI Major Sectoral | Agriculture · Industry · Services · Retail (Housing, Auto, Credit Card, Education, Other) |
| **Bank group** | RBI (all tables) | PSB / private / foreign / small-finance / All-SCBs |
| **Time** | RBI | quarterly (sectoral), annual (bank-wise), monthly (credit) |
| **Loan size** | RBI credit-by-size | ticket-size bands — *advances only, not NPA* |
| **Asset class** | Securitization reports | auto · PL · SME · housing · MFI |
| **Vintage / seasoning** | Securitization reports | months-on-book delinquency curves |
| **Credit score** | Bureau reports (gated) | score band → 90+ dpd |
| **Geography** | RBI / MFIN | state-wise |

## What it means for the model

- ✅ **Calibrated to structured data now**: three aggregate anchors — retail
  GNPA, industry GNPA, prepayment CPR.
- 🟡 **Calibratable with manual curation (PDF)**: seasoning curve,
  credit-score→default, prepay-by-asset-class.
- ❌ **Not calibratable**: loan-level risk drivers (DTI, LTV, income),
  MSME-specific NPA.

The key structural point: free data stratifies by **"who holds the risk"**
(sector, bank group, ticket size) — a *portfolio* view. What a loan-level
model needs — **"why does a given borrower default"** (score, DTI, LTV,
seasoning) — is what bureau and rating-agency PDFs monetize, and therefore
not in the open API. The model's three calibrated anchors live in the first
(portfolio) layer; everything in the second (borrower) layer is assumed.

## Sources

- RBI DBIE (dbie.rbi.org.in) · RBIH DBIE mirror (dbie.rbihub.in)
- ICRA / CRISIL / CARE pool-performance reports
- Sa-Dhan / MFIN microfinance reports
- Measure of India (measure.thisindianlife.today) — RBI republished, Cloudflare-gated
