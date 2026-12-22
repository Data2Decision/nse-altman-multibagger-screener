import os
import time
import random
import warnings
import logging

# Silence yfinance 404/delisted console spam
yf_logger = logging.getLogger("yfinance")
yf_logger.disabled = True
yf_logger.propagate = False

from io import StringIO
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yfinance as yf
from bs4 import BeautifulSoup
from scipy.stats import norm
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")

NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
CACHE_FILE = "nse_equity_list.csv"

# In-memory cache so Stage 3 reuses Stage 2's fetched pages without hitting Screener twice
SOUP_CACHE = {}


def _create_resilient_session():
    """Creates a pooled HTTP session with automatic retry & exponential backoff."""
    session = requests.Session()
    retry_strategy = Retry(
        total=4,
        backoff_factor=2,  # Waits 2s, 4s, 8s, 16s on failures
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    })
    return session


SESSION = _create_resilient_session()


def get_nse_tickers(refresh=False):
    """Downloads and caches the official NSE active equity list."""
    if os.path.exists(CACHE_FILE) and not refresh:
        df = pd.read_csv(CACHE_FILE)
    else:
        print("Downloading official NSE equity list...")
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/csv,*/*",
        }
        resp = requests.get(NSE_EQUITY_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        df.columns = [c.strip() for c in df.columns]
        df = df[df["SERIES"].str.strip() == "EQ"]  # Keep only standard EQ series
        df.to_csv(CACHE_FILE, index=False)

    symbols = df["SYMBOL"].str.strip().tolist()
    return symbols


def _get_total_liabilities(bs_row):
    """Computes Total Liabilities = Total Assets - Net Worth (Equity + Reserves)."""
    total_assets = clean_num(bs_row.get("Total Assets", 0))
    eq_cap = clean_num(bs_row.get("Equity Capital", 0))
    reserves = clean_num(bs_row.get("Reserves", 0))
    total_liab = total_assets - (eq_cap + reserves)
    if total_liab <= 0:
        total_liab = clean_num(bs_row.get("Borrowings", 0)) + clean_num(bs_row.get("Other Liabilities", 0))
    return max(total_liab, 0.1)


def compute_altman_z(total_assets, nwc, retained_earnings, ebit, mcap, total_liab, sales):
    """5-Factor Altman Z-Score using Total Liabilities in X4 to prevent zero-debt spikes."""
    if not total_assets or total_assets <= 0:
        return None

    x1 = nwc / total_assets                # Weight: 1.2
    x2 = retained_earnings / total_assets  # Weight: 1.4
    x3 = ebit / total_assets               # Weight: 3.3
    x4 = mcap / max(total_liab, 0.1)       # Weight: 0.6
    x5 = sales / total_assets              # Weight: 1.0

    z_score = (1.2 * x1) + (1.4 * x2) + (3.3 * x3) + (0.6 * x4) + (1.0 * x5)
    default_prob = norm.cdf(-z_score)

    return {
        "X1_NWC_TA": round(x1, 3),
        "X2_RE_TA": round(x2, 3),
        "X3_EBIT_TA": round(x3, 3),
        "X4_MCap_Liab": round(x4, 3),
        "X5_Sales_TA": round(x5, 3),
        "Z_Score": round(z_score, 2),
        "Default_Prob_%": round(default_prob * 100, 2),
    }


def _fetch_screener_soup(sym):
    """Tries Consolidated first, falls back to Standalone, with caching and error handling."""
    if sym in SOUP_CACHE:
        soup = SOUP_CACHE[sym]
        pnl_df = parse_screener_table(soup, "profit-loss")
        bs_df = parse_screener_table(soup, "balance-sheet")
        return soup, pnl_df, bs_df

    for suffix in ("consolidated/", ""):
        url = f"https://www.screener.in/company/{sym}/{suffix}"
        try:
            resp = SESSION.get(url, timeout=15)
            if resp.status_code == 429:
                time.sleep(5)
                resp = SESSION.get(url, timeout=15)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                pnl_df = parse_screener_table(soup, "profit-loss")
                bs_df = parse_screener_table(soup, "balance-sheet")
                if not pnl_df.empty and not bs_df.empty:
                    SOUP_CACHE[sym] = soup
                    return soup, pnl_df, bs_df
        except requests.exceptions.RequestException as e:
            print(f"\n[WARNING] Connection issue for {sym} ({suffix or 'standalone'}): {e}", flush=True)
            time.sleep(3)
            continue

    return None, pd.DataFrame(), pd.DataFrame()


def filter_under_price(symbols, min_price, max_price, batch_size=300):
    """Stage 1: Batch-downloads latest prices and returns stocks between min_price and max_price."""
    affordable = {}
    ns_tickers = [f"{s}.NS" for s in symbols]
    total = len(ns_tickers)

    for i in range(0, total, batch_size):
        batch = ns_tickers[i : i + batch_size]
        print(f"Checking prices: {min(i + batch_size, total)} / {total} stocks...", flush=True)
        try:
            data = yf.download(batch, period="5d", progress=False, threads=True)["Close"]
            if isinstance(data, pd.Series):
                latest = data.dropna()
                if not latest.empty and (min_price <= latest.iloc[-1] <= max_price):
                    affordable[batch[0].replace(".NS", "")] = float(latest.iloc[-1])
            else:
                latest = data.iloc[-1].dropna()
                in_range = latest[(latest >= min_price) & (latest <= max_price)]
                for ticker_ns, price in in_range.items():
                    affordable[ticker_ns.replace(".NS", "")] = float(price)
        except Exception:
            continue

    print(f"\nFound {len(affordable)} NSE stocks trading between ₹{min_price} and ₹{max_price}.", flush=True)
    return affordable


def _evaluate_single_stock(sym, price, min_z):
    """Stage 2: Evaluates current fundamentals directly from Screener.in."""
    try:
        # Jittered delay to prevent bursts across worker threads
        time.sleep(random.uniform(0.8, 1.5))
        soup, pnl_df, bs_df = _fetch_screener_soup(sym)
        if soup is None or "Financing Profit" in pnl_df.columns:
            return None

        mcap = 0.0
        for li in soup.select("#top-ratios li"):
            name = li.find("span", class_="name")
            val = li.find("span", class_="number")
            if name and val and "Market Cap" in name.text:
                mcap = clean_num(val.text)
                break

        latest_pnl = pnl_df.iloc[-1]
        latest_bs = bs_df.iloc[-1]

        sales = clean_num(latest_pnl.get("Sales", 0))
        op_profit = clean_num(latest_pnl.get("Operating Profit", 0))
        dep = clean_num(latest_pnl.get("Depreciation", 0))
        ebit = op_profit - dep

        total_assets = clean_num(latest_bs.get("Total Assets", 0))
        reserves = clean_num(latest_bs.get("Reserves", 0))
        total_liab = _get_total_liabilities(latest_bs)
        other_assets = clean_num(latest_bs.get("Other Assets", 0))
        other_liab = clean_num(latest_bs.get("Other Liabilities", 0))
        nwc = other_assets - other_liab

        res = compute_altman_z(total_assets, nwc, reserves, ebit, mcap, total_liab, sales)
        if res and res["Z_Score"] >= min_z:
            title_tag = soup.find("h1")
            comp_name = title_tag.text.strip() if title_tag else sym
            res["Symbol"] = sym
            res["Company"] = comp_name
            res["Price_INR"] = round(price, 2)
            res["MCap_Cr"] = round(mcap, 2)
            return res
    except Exception:
        return None
    return None


def screen_current_z(affordable_dict, min_z=3.0):
    """Stage 2: Evaluates fundamentals in parallel (3 threads) with live progress."""
    passed = []
    items = list(affordable_dict.items())
    total = len(items)
    print(f"\nEvaluating fundamentals for {total} stocks...", flush=True)

    # Reduced max_workers from 4 to 3 so Screener.in does not refuse connections
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(_evaluate_single_stock, sym, price, min_z): sym for sym, price in items}
        for idx, future in enumerate(as_completed(futures), 1):
            if idx % 15 == 0 or idx == total:
                print(f"Progress: {idx} / {total} stocks checked...", flush=True)
            result = future.result()
            if result:
                passed.append(result)

    print("Screening complete.", flush=True)
    if not passed:
        return pd.DataFrame()

    df = pd.DataFrame(passed)
    cols = ["Symbol", "Company", "Price_INR", "MCap_Cr", "Z_Score", "Default_Prob_%",
            "X1_NWC_TA", "X2_RE_TA", "X3_EBIT_TA", "X4_MCap_Liab", "X5_Sales_TA"]
    return df[cols].sort_values(by="Z_Score", ascending=False).reset_index(drop=True)


def clean_num(val):
    """Converts Screener strings like '1,245.50' or '45%' into clean floats."""
    if pd.isna(val):
        return 0.0
    s = str(val).replace(",", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_screener_table(soup, section_id):
    """Extracts a Screener.in section table with datetime index."""
    sec = soup.find("section", {"id": section_id})
    if not sec:
        return pd.DataFrame()
    table = sec.find("table")
    df = pd.read_html(StringIO(str(table)))[0]
    df.iloc[:, 0] = df.iloc[:, 0].astype(str).str.replace("+", "", regex=False).str.strip()
    df.set_index(df.columns[0], inplace=True)
    df = df.T
    df.index = pd.to_datetime(df.index.str.strip(), format="%b %Y", errors="coerce") + pd.offsets.MonthEnd(1)
    df = df[df.index.notna()].sort_index()
    return df


def extract_multibagger_signals(soup, price_series=None):
    """Extracts Ownership, Cash Flow, Growth, and Trend signals from existing Screener soup."""
    signals = {}

    # 1. Shareholding Pattern (Promoter, FII, DII, Pledge)
    sh_df = parse_screener_table(soup, "shareholding")
    if not sh_df.empty and len(sh_df) >= 2:
        curr_sh = sh_df.iloc[-1]
        prev_sh = sh_df.iloc[-4] if len(sh_df) >= 4 else sh_df.iloc[0]

        prom_curr = clean_num(curr_sh.get("Promoters", 0))
        prom_prev = clean_num(prev_sh.get("Promoters", 0))
        fii_curr = clean_num(curr_sh.get("FIIs", 0))
        fii_prev = clean_num(prev_sh.get("FIIs", 0))
        dii_curr = clean_num(curr_sh.get("DIIs", 0))
        dii_prev = clean_num(prev_sh.get("DIIs", 0))
        pledge = clean_num(curr_sh.get("Pledged percentage", 0))

        signals["Promoter_%"] = round(prom_curr, 2)
        signals["Promoter_Chg_1Y"] = round(prom_curr - prom_prev, 2)
        signals["FII_%"] = round(fii_curr, 2)
        signals["FII_Chg_1Y"] = round(fii_curr - fii_prev, 2)
        signals["DII_%"] = round(dii_curr, 2)
        signals["DII_Chg_1Y"] = round(dii_curr - dii_prev, 2)
        signals["Pledge_%"] = round(pledge, 2)

    # 2. Cash Flow Conversion (3-Year CFO vs Net Profit)
    cf_df = parse_screener_table(soup, "cash-flow")
    pnl_df = parse_screener_table(soup, "profit-loss")
    if not cf_df.empty and not pnl_df.empty:
        cfo_3y = sum(clean_num(x) for x in cf_df.tail(3).get("Cash from Operating Activity", []))
        np_3y = sum(clean_num(x) for x in pnl_df.tail(3).get("Net Profit", []))
        signals["CFO_to_NP_3Y"] = round(cfo_3y / np_3y, 2) if np_3y > 0 else 0.0

    # 3. Latest Quarter YoY Sales & Profit Growth
    q_df = parse_screener_table(soup, "quarters")
    if len(q_df) >= 5:
        sales_now = clean_num(q_df.iloc[-1].get("Sales", 0))
        sales_yoy = clean_num(q_df.iloc[-5].get("Sales", 0))
        np_now = clean_num(q_df.iloc[-1].get("Net Profit", 0))
        np_yoy = clean_num(q_df.iloc[-5].get("Net Profit", 0))

        signals["Q_Sales_YoY_%"] = round(((sales_now - sales_yoy) / abs(sales_yoy)) * 100, 1) if sales_yoy else 0.0
        signals["Q_Profit_YoY_%"] = round(((np_now - np_yoy) / abs(np_yoy)) * 100, 1) if np_yoy else 0.0

    # 4. Technical Stage-2 Check (Price > 200-Day EMA)
    if price_series is not None and len(price_series) >= 200:
        ema_200 = price_series.ewm(span=200, adjust=False).mean().iloc[-1]
        signals["Above_200EMA"] = bool(price_series.iloc[-1] > ema_200)

    return signals


def analyze_all_12_quarters(shortlist_df, min_z=3.0):
    """Stage 3: Automatically checks 12-quarter history for all shortlisted stocks."""
    syms = shortlist_df["Symbol"].tolist()
    ns_tickers = [f"{s}.NS" for s in syms]

    print(f"\nBatch-downloading 4-year price history for {len(syms)} shortlisted stocks...", flush=True)
    hist_close = yf.download(ns_tickers, period="4y", progress=False, threads=True)["Close"]
    if isinstance(hist_close, pd.Series):
        hist_close = hist_close.to_frame(name=ns_tickers[0])
    hist_close.index = hist_close.index.tz_localize(None)

    final_summary = []
    all_sheets = {}

    for idx, row in shortlist_df.iterrows():
        sym = row["Symbol"]
        curr_price = row["Price_INR"]
        curr_mcap = row["MCap_Cr"]
        shares_cr = (curr_mcap / curr_price) if curr_price > 0 else 0

        print(f"Checking 12Q history [{idx + 1}/{len(syms)}]: {sym:<15}", end="\r", flush=True)

        # Uses SOUP_CACHE automatically — zero extra network calls for cached stocks!
        soup, pnl_df, bs_df = _fetch_screener_soup(sym)
        if soup is None:
            continue

        q_df = parse_screener_table(soup, "quarters").tail(12)
        if q_df.empty or bs_df.empty:
            continue

        ticker_col = f"{sym}.NS"
        price_series = hist_close[ticker_col].dropna() if ticker_col in hist_close.columns else pd.Series(dtype=float)

        records = []
        for q_date, q_row in q_df.iterrows():
            ann_sales = clean_num(q_row.get("Sales", 0)) * 4
            op_profit = clean_num(q_row.get("Operating Profit", 0))
            dep = clean_num(q_row.get("Depreciation", 0))
            ann_ebit = (op_profit - dep) * 4

            valid_bs_dates = bs_df.index[bs_df.index <= q_date]
            bs_row = bs_df.loc[valid_bs_dates[-1]] if len(valid_bs_dates) > 0 else bs_df.iloc[0]

            reserves = clean_num(bs_row.get("Reserves", 0))
            total_liab = _get_total_liabilities(bs_row)
            total_assets = clean_num(bs_row.get("Total Assets", 0))
            other_assets = clean_num(bs_row.get("Other Assets", 0))
            other_liab = clean_num(bs_row.get("Other Liabilities", 0))
            nwc = other_assets - other_liab

            q_price = price_series.asof(q_date) if not price_series.empty else np.nan
            mcap_cr = (q_price * shares_cr) if pd.notna(q_price) and shares_cr > 0 else curr_mcap

            res = compute_altman_z(total_assets, nwc, reserves, ann_ebit, mcap_cr, total_liab, ann_sales)
            if res:
                res["Quarter"] = q_date.strftime("%b %Y")
                res["Close_Price"] = round(float(q_price), 2) if pd.notna(q_price) else np.nan
                records.append(res)

        if not records:
            continue

        q_res_df = pd.DataFrame(records)
        cols = ["Quarter", "Close_Price", "Z_Score", "Default_Prob_%",
                "X1_NWC_TA", "X2_RE_TA", "X3_EBIT_TA", "X4_MCap_Liab", "X5_Sales_TA"]
        q_res_df = q_res_df[cols]
        all_sheets[sym[:31]] = q_res_df

        avg_z = round(q_res_df["Z_Score"].mean(), 2)
        min_q_z = round(q_res_df["Z_Score"].min(), 2)
        safe_quarters = int((q_res_df["Z_Score"] >= min_z).sum())

        if avg_z >= min_z:
            mb_signals = extract_multibagger_signals(soup, price_series)
            entry = {
                "Symbol": sym,
                "Company": row["Company"],
                "Price_INR": curr_price,
                "Current_Z": row["Z_Score"],
                "Avg_12Q_Z": avg_z,
                "Min_12Q_Z": min_q_z,
                "Safe_Quarters": f"{safe_quarters}/{len(q_res_df)}",
                "Avg_Default_Prob_%": round(norm.cdf(-avg_z) * 100, 2),
            }
            entry.update(mb_signals)
            final_summary.append(entry)

    print("\n12-Quarter automated check complete.", flush=True)
    if not final_summary:
        return pd.DataFrame(), all_sheets

    final_df = pd.DataFrame(final_summary).sort_values(by="Avg_12Q_Z", ascending=False).reset_index(drop=True)
    return final_df, all_sheets


if __name__ == "__main__":
    print("=" * 60)
    print("   ALTMAN 5-FACTOR AUTOMATED PENNY STOCK SCREENER")
    print("=" * 60)

    min_price = float(input("\n1. Enter minimum share price (₹) [Default 0]: ") or 0)
    max_price = float(input("2. Enter maximum share price (₹): "))
    min_z = float(input("3. Enter minimum Altman Z-Score [Default 3.0]: ") or 3.0)

    symbols = get_nse_tickers()
    affordable = filter_under_price(symbols, min_price, max_price)
    shortlist_df = screen_current_z(affordable, min_z=min_z)

    if shortlist_df.empty:
        print(f"\nNo non-financial NSE stocks under ₹{max_price} scored >= {min_z}.")
    else:
        print(f"\n--- STAGE 2: {len(shortlist_df)} COMPANIES PASSED CURRENT Z-SCORE >= {min_z} ---")
        print(shortlist_df[["Symbol", "Company", "Price_INR", "Z_Score", "Default_Prob_%"]].to_string(index=False))

        # Automatically run Stage 3 across all shortlisted companies
        final_df, all_sheets = analyze_all_12_quarters(shortlist_df, min_z=min_z)

        output_file = f"Altman_Final_Screened_Under_{int(max_price)}.xlsx"
        with pd.ExcelWriter(output_file) as writer:
            shortlist_df.to_excel(writer, sheet_name="Stage2_Current_Pass", index=False)
            if not final_df.empty:
                final_df.to_excel(writer, sheet_name="Stage3_Final_12Q_Rank", index=False)
            for sheet_name, df_q in all_sheets.items():
                df_q.to_excel(writer, sheet_name=sheet_name, index=False)

        if final_df.empty:
            print(f"\nNo stocks maintained a 12-Quarter Average Z-Score >= {min_z}.")
        else:
            print(f"\n--- FINAL WINNERS (12-QUARTER AVG Z-SCORE >= {min_z}) ---")
            print(final_df.to_string(index=False))

        print(f"\nSaved complete multi-tab workbook to: {output_file}")