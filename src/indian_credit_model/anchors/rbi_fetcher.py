"""Download RBI sectoral GNPA anchors from the RBIH DBIE data API.

Fetches the "Major Sectoral" tab of RBI DBIE Report 1221 (quarterly, bank-wise
and bank-group-wise), extracts the "All Scheduled Commercial Banks" aggregate
row, and returns the latest Retail (consumer) and Industry (SME) GNPA ratios.
"""
import json
import urllib.request

import pandas as pd

API_BASE = "https://data-api.dbie.rbihub.in"
TABLE = "financial_sector/r1221_variables_to_be_published_bank_and_bank_group_wise_for_pu"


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


def fetch_rbi_anchors() -> dict:
    df = _fetch_major_sectoral()
    df["period"] = df["c1"].replace("", pd.NA).ffill()
    agg = df[df["c2"].astype(str).str.upper() == "ALL SCHEDULED COMMERCIAL BANKS"].copy()
    agg["retail"] = agg["c23"].apply(_to_float)
    agg["industry"] = agg["c17"].apply(_to_float)
    # The source file is ordered newest-first; sort by parsed period for safety.
    agg["_dt"] = pd.to_datetime(agg["period"], format="%d/%m/%Y", errors="coerce")
    agg = agg.dropna(subset=["retail", "_dt"]).sort_values("_dt", ascending=False)

    latest = agg.iloc[0]
    consumer = latest["retail"] / 100.0
    as_of = str(latest["period"])

    industry_rows = agg.dropna(subset=["industry"])
    sme = float(industry_rows.iloc[0]["industry"]) / 100.0

    return {
        "consumer_gnpa_ratio": consumer,
        "sme_gnpa_ratio": sme,
        "as_of": as_of,
        "source": "RBI DBIE Report 1221 (Major Sectoral) via RBIH data API",
    }
