import os
import glob
import time
import random
import warnings
from io import StringIO

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup

warnings.filterwarnings("ignore")


def _create_resilient_session():
    session = requests.Session()
    retry_strategy = Retry(
        total=4,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    })
    return session


SESSION = _create_resilient_session()


def clean_num(val):
    if pd.isna(val):
        return 0.0
    s = str(val).replace(",", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_screener_table(soup, section_id):
    sec = soup.find("section", {"id": section_id})
    if not sec:
        return pd.DataFrame()
    table = sec.find("table")
    if not table:
        return pd.DataFrame()
    df = pd.read_html(StringIO(str(table)))[0]
    df.iloc[:, 0] = df.iloc[:, 0].astype(str).str.replace("+", "", regex=False).str.strip()
    df.set_index(df.columns[0], inplace=True)
    df = df.T
    df.index = pd.to_datetime(df.index.str.strip(), format="%b %Y", errors="coerce") + pd.offsets.MonthEnd(1)
    df = df[df.index.notna()].sort_index()
    return df


def fetch_deep_catalysts(sym):
    """Fetches OPM expansion, Debt reduction, ROCE, and Market Cap from Screener.in."""
    time.sleep(random.uniform(0.8, 1.5))
    for suffix in ("consolidated/", ""):
        url = f"https://www.screener.in/company/{sym}/{suffix}"
        try:
            resp = SESSION.get(url, timeout=15)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                q_df = parse_screener_table(soup, "quarters")
                bs_df = parse_screener_table(soup, "balance-sheet")
                if q_df.empty or bs_df.empty:
                    continue

                # 1. Top Ratios (ROCE, ROE, Sales Growth)
                roce = 0.0
                roe = 0.0
                for li in soup.select("#top-ratios li"):
                    name = li.find("span", class_="name")
                    val = li.find("span", class_="number")
                    if name and val:
                        label = name.text.strip()
                        if "ROCE" in label:
                            roce = clean_num(val.text)
                        elif "ROE" in label:
                            roe = clean_num(val.text)

                # 2. OPM Expansion (Latest Quarter vs 4 Quarters Ago)
                opm_now = clean_num(q_df.iloc[-1].get("OPM %", 0))
                opm_yoy = clean_num(q_df.iloc[-5].get("OPM %", 0)) if len(q_df) >= 5 else opm_now
                opm_expansion = round(opm_now - opm_yoy, 2)

                # 3. Debt Reduction (Latest Borrowings vs Previous Year Borrowings)
                debt_now = clean_num(bs_df.iloc[-1].get("Borrowings", 0))
                debt_prev = clean_num(bs_df.iloc[-2].get("Borrowings", 0)) if len(bs_df) >= 2 else debt_now
                debt_chg_pct = round(((debt_now - debt_prev) / debt_prev) * 100, 1) if debt_prev > 0 else 0.0

                return {
                    "ROCE_%": roce,
                    "ROE_%": roe,
                    "Latest_OPM_%": opm_now,
                    "OPM_YoY_Bps_Chg": round(opm_expansion * 100, 0),
                    "Borrowings_Cr": debt_now,
                    "Debt_YoY_Chg_%": debt_chg_pct,
                }
        except requests.exceptions.RequestException:
            continue

    return {
        "ROCE_%": 0.0,
        "ROE_%": 0.0,
        "Latest_OPM_%": 0.0,
        "OPM_YoY_Bps_Chg": 0.0,
        "Borrowings_Cr": 0.0,
        "Debt_YoY_Chg_%": 0.0,
    }


def compute_z_momentum(xl_file, sym):
    """Reads the stock's 12-quarter tab from the existing Excel file to check Z-Score trajectory."""
    sheet_name = sym[:31]
    try:
        q_df = pd.read_excel(xl_file, sheet_name=sheet_name)
        if len(q_df) < 4 or "Z_Score" not in q_df.columns:
            return 0.0, "Insufficient Data"
        recent_avg = q_df["Z_Score"].tail(4).mean()
        older_avg = q_df["Z_Score"].iloc[:-4].mean()
        diff = round(recent_avg - older_avg, 2)
        trend = "Improving" if diff > 0.25 else ("Stable" if diff >= -0.25 else "Declining")
        return diff, trend
    except Exception:
        return 0.0, "Unknown"


def score_multibagger_candidate(row, deep, z_diff):
    """Scores each stock out of 100 across 5 multibagger pillars and tags key triggers."""
    score = 0
    triggers = []

    # --- PILLAR 1: Earnings & Margin Acceleration (Max 30 pts) ---
    sales_g = clean_num(row.get("Q_Sales_YoY_%", 0))
    profit_g = clean_num(row.get("Q_Profit_YoY_%", 0))
    opm_bps = clean_num(deep.get("OPM_YoY_Bps_Chg", 0))

    if sales_g >= 25:
        score += 10
        triggers.append(f"Sales +{sales_g:.0f}% YoY")
    elif sales_g >= 12:
        score += 6

    if profit_g >= 35:
        score += 12
        triggers.append(f"PAT +{profit_g:.0f}% YoY")
    elif profit_g >= 15:
        score += 7

    if opm_bps >= 200 and deep.get("Latest_OPM_%", 0) > 8:
        score += 8
        triggers.append(f"OPM +{opm_bps/100:.1f}%")
    elif opm_bps > 0:
        score += 4

    # --- PILLAR 2: Cash Flow & Capital Efficiency (Max 25 pts) ---
    cfo_np = clean_num(row.get("CFO_to_NP_3Y", 0))
    roce = clean_num(deep.get("ROCE_%", 0))

    if cfo_np >= 1.0:
        score += 10
        triggers.append(f"Strong Cash Conv ({cfo_np}x)")
    elif cfo_np >= 0.7:
        score += 6

    if roce >= 18:
        score += 10
        triggers.append(f"High ROCE ({roce}%)")
    elif roce >= 12:
        score += 6

    if z_diff > 0.25:
        score += 5
        triggers.append("Z-Score Rising")
    elif z_diff >= 0:
        score += 2

    # --- PILLAR 3: Smart Money & Promoter Conviction (Max 25 pts) ---
    pledge = clean_num(row.get("Pledge_%", 0))
    prom_chg = clean_num(row.get("Promoter_Chg_1Y", 0))
    fii_chg = clean_num(row.get("FII_Chg_1Y", 0))
    dii_chg = clean_num(row.get("DII_Chg_1Y", 0))
    prom_hold = clean_num(row.get("Promoter_%", 0))

    if pledge == 0 and prom_hold >= 45:
        score += 8
    elif pledge > 10:
        score -= 10  # Penalty for high promoter pledging
        triggers.append(f"RED FLAG: Pledge {pledge}%")

    if prom_chg > 0.2:
        score += 9
        triggers.append(f"Promoter Buying (+{prom_chg}%)")
    elif prom_chg == 0 and prom_hold >= 50:
        score += 4

    if (fii_chg + dii_chg) > 0.5:
        score += 8
        triggers.append(f"FII/DII Accumulating (+{fii_chg + dii_chg:.1f}%)")
    elif (fii_chg + dii_chg) > 0:
        score += 4

    # --- PILLAR 4: Balance Sheet De-leveraging (Max 10 pts) ---
    debt_chg = clean_num(deep.get("Debt_YoY_Chg_%", 0))
    borrowings = clean_num(deep.get("Borrowings_Cr", 0))

    if borrowings == 0:
        score += 10
        triggers.append("Zero Debt")
    elif debt_chg <= -15:
        score += 10
        triggers.append(f"Debt Cut {abs(debt_chg):.0f}%")
    elif debt_chg < 0:
        score += 5

    # --- PILLAR 5: Stage-2 Technical Trend & Consistency (Max 10 pts) ---
    above_200 = bool(row.get("Above_200EMA", False))
    safe_q_str = str(row.get("Safe_Quarters", "0/12"))
    try:
        passed_q, total_q = map(int, safe_q_str.split("/"))
        consistency = passed_q / max(total_q, 1)
    except Exception:
        consistency = 0

    if above_200:
        score += 6
        triggers.append("Above 200 EMA")

    if consistency >= 0.9:
        score += 4

    final_score = max(0, min(100, score))

    if final_score >= 70:
        tier = "Tier 1: High-Conviction Multibagger Setup"
    elif final_score >= 50:
        tier = "Tier 2: Emerging Turnaround / Watchlist"
    else:
        tier = "Tier 3: Value Trap / Weak Momentum"

    return final_score, tier, " | ".join(triggers) if triggers else "Steady Fundamentals"


def find_latest_altman_file():
    files = sorted(glob.glob("Altman_Final_Screened_Under_*.xlsx"), key=os.path.getmtime, reverse=True)
    return files[0] if files else None


if __name__ == "__main__":
    print("=" * 65)
    print("   MULTIBAGGER CATALYST & MOMENTUM EXTRACTOR (FROM ALTMAN OUTPUT)")
    print("=" * 65)

    default_file = find_latest_altman_file()
    prompt_msg = f"\nEnter Altman Excel filename [Default: {default_file}]: " if default_file else "\nEnter Altman Excel filename: "
    xl_file = input(prompt_msg).strip() or default_file

    if not xl_file or not os.path.exists(xl_file):
        print(f"Error: File '{xl_file}' not found. Run altman_screener.py first.")
        exit(1)

    try:
        stage3_df = pd.read_excel(xl_file, sheet_name="Stage3_Final_12Q_Rank")
    except Exception as e:
        print(f"Could not read 'Stage3_Final_12Q_Rank' sheet: {e}")
        exit(1)

    if stage3_df.empty:
        print("No stocks found in Stage3_Final_12Q_Rank.")
        exit(0)

    print(f"\nLoaded {len(stage3_df)} fundamentally safe stocks from {xl_file}.")
    print("Scanning deep catalysts (OPM expansion, ROCE, Debt reduction, Z-Momentum)...\n")

    enriched_rows = []
    total = len(stage3_df)

    for idx, row in stage3_df.iterrows():
        sym = str(row["Symbol"]).strip()
        print(f"Analyzing catalysts [{idx + 1}/{total}]: {sym:<15}", end="\r", flush=True)

        deep = fetch_deep_catalysts(sym)
        z_diff, z_trend = compute_z_momentum(xl_file, sym)
        mb_score, tier, catalyst_summary = score_multibagger_candidate(row, deep, z_diff)

        record = row.to_dict()
        record.update(deep)
        record["Z_Score_Momentum"] = z_diff
        record["Z_Trend"] = z_trend
        record["Multibagger_Score_100"] = mb_score
        record["Conviction_Tier"] = tier
        record["Key_Catalysts"] = catalyst_summary
        enriched_rows.append(record)

    print("\nCatalyst extraction complete!\n")

    ranked_df = pd.DataFrame(enriched_rows).sort_values(
        by=["Multibagger_Score_100", "Q_Profit_YoY_%", "Avg_12Q_Z"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    # Filter out value traps (negative cash conversion or heavy promoter pledge)
    clean_candidates = ranked_df[
        (ranked_df["Pledge_%"] <= 5.0) &
        (ranked_df["CFO_to_NP_3Y"] >= 0.5) &
        (ranked_df["Multibagger_Score_100"] >= 50)
    ].copy()

    out_name = xl_file.replace("Altman_Final_Screened", "Potential_Multibaggers")
    with pd.ExcelWriter(out_name) as writer:
        clean_candidates.to_excel(writer, sheet_name="Top_Multibagger_Picks", index=False)
        ranked_df.to_excel(writer, sheet_name="All_Stage3_Scored", index=False)

    display_cols = [
        "Symbol", "Price_INR", "Multibagger_Score_100", "ROCE_%",
        "Q_Sales_YoY_%", "Q_Profit_YoY_%", "Promoter_Chg_1Y", "Above_200EMA", "Key_Catalysts"
    ]
    available_cols = [c for c in display_cols if c in clean_candidates.columns]

    if clean_candidates.empty:
        print("No stocks met the strict >= 50 Multibagger Score threshold. Check 'All_Stage3_Scored' in Excel.")
    else:
        print(f"--- TOP {len(clean_candidates)} POTENTIAL MULTIBAGGER CANDIDATES ---")
        print(clean_candidates[available_cols].to_string(index=False))

    print(f"\nSaved ranked multibagger report to: {out_name}")
