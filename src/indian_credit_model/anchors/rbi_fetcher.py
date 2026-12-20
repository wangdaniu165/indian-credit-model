"""Download RBI sectoral GNPA data from the RBIH DBIE data API.

Fetches the "Major Sectoral" tab of RBI DBIE Report 1221 (quarterly, bank-wise
and bank-group-wise), extracts the "All Scheduled Commercial Banks" aggregate
series, and derives the Retail (consumer) and Industry (SME) GNPA anchors.
"""
import json
import urllib.request

import pandas as pd

API_BASE = "https://data-api.dbie.rbihub.in"
TABLE = "financial_sector/r1221_variables_to_be_published_bank_and_bank_group_wise_for_pu"

# output column -> source cell in the "Major Sectoral" aggregate row
_SECTOR_GNPA_PCT = {
    "total_gnpa_pct": "c5",
    "agriculture_gnpa_pct": "c14",
    "industry_gnpa_pct": "c17",
    "services_gnpa_pct": "c20",
    "retail_gnpa_pct": "c23",
    "housing_gnpa_pct": "c29",
    "auto_gnpa_pct": "c32",
    "credit_card_gnpa_pct": "c35",
    "education_gnpa_pct": "c38",
    "other_retail_gnpa_pct": "c41",
}


def _fetch_major_sectoral() -> pd.DataFrame:
    cols = None
    rows = []
    offset = 0
    while True:
        url = f"{API_BASE}/api/tables/{TABLE}/rows?limit=5000&offset={offset}"
        with urllib.request.urlopen(url, timeout=60) as r:
            resp = json.load(r)
        cols = cols or resp.get("columns", [])
        batch = resp.get("rows", [])
        for row in batch:
            d = dict(zip(cols, row))
            if d.get("tab") == "Major Sectoral":
                rows.append(d)
        offset += len(batch)
        if not batch or offset >= 40000:
            break
    return pd.DataFrame(rows)


def _to_float(v):
    if v is None or str(v).strip() == "":
        return None
    return float(str(v).replace(",", ""))


def fetch_sectoral_series() -> pd.DataFrame:
    """Return the quarterly sectoral GNPA series (percent) for All SCBs."""
    df = _fetch_major_sectoral()
    df["period"] = df["c1"].replace("", pd.NA).ffill()
    agg = df[df["c2"].astype(str).str.upper() == "ALL SCHEDULED COMMERCIAL BANKS"].copy()

    out = pd.DataFrame({"period": agg["period"].values})
    for name, col in _SECTOR_GNPA_PCT.items():
        out[name] = agg[col].apply(_to_float).values

    out["_dt"] = pd.to_datetime(out["period"], format="%d/%m/%Y", errors="coerce")
    out = out.dropna(subset=["_dt"]).sort_values("_dt")
    out["period"] = out["_dt"].dt.strftime("%Y-%m-%d")
    return out.drop(columns=["_dt"]).reset_index(drop=True)


def fetch_rbi_anchors() -> dict:
    s = fetch_sectoral_series()
    latest = s.iloc[-1]
    consumer = latest["retail_gnpa_pct"] / 100.0
    as_of = str(latest["period"])
    sme_rows = s.dropna(subset=["industry_gnpa_pct"])
    sme = float(sme_rows.iloc[-1]["industry_gnpa_pct"]) / 100.0
    return {
        "consumer_gnpa_ratio": consumer,
        "sme_gnpa_ratio": sme,
        "as_of": as_of,
        "source": "RBI DBIE Report 1221 (Major Sectoral) via RBIH data API",
    }


def save_sectoral_series(path: str) -> pd.DataFrame:
    s = fetch_sectoral_series()
    s.to_csv(path, index=False)
    return s


def refresh_anchor_csvs(consumer_path: str, sme_path: str) -> dict:
    """Update the gnpa_ratio rows of the committed anchor CSVs from live RBI data."""
    a = fetch_rbi_anchors()
    for path, value, src in [
        (consumer_path, a["consumer_gnpa_ratio"], "RBI DBIE Report 1221 (Major Sectoral) - Retail Loans"),
        (sme_path, a["sme_gnpa_ratio"], "RBI DBIE Report 1221 (Major Sectoral) - Industry (SME proxy)"),
    ]:
        df = pd.read_csv(path)
        mask = df["metric"] == "gnpa_ratio"
        df.loc[mask, "value"] = value
        df.loc[mask, "as_of"] = a["as_of"]
        df.loc[mask, "source"] = src
        df.to_csv(path, index=False)
    return a
