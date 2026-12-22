# NSE Altman Z-Score & Multibagger Catalyst Screener

An automated two-script Python pipeline that screens NSE-listed non-financial equities for **balance sheet solvency (5-Factor Altman Z-Score)** over a rolling 12-quarter window, then ranks surviving companies using a **100-point Multibagger Catalyst Model**.

## How It Works

### Stage 1–3: `altman_screener.py`
1. **Price Universe Filter:** Downloads the official NSE `EQUITY_L.csv` active EQ-series list and batch-filters stocks within your target price range via `yfinance`.
2. **Current Altman Z-Score:** Pulls Consolidated (with Standalone fallback) financials from Screener.in using pooled retry sessions and evaluates the 5-factor Z-Score (`X4` uses Total Liabilities to avoid zero-debt distortion).
3. **12-Quarter Consistency & Signal Extraction:** Reuses cached HTML pages to compute rolling 12-quarter Z-Scores alongside Promoter/FII/DII changes, pledge %, 3Y CFO/Net Profit conversion, YoY growth, and 200-day EMA trend. Outputs `Altman_Final_Screened_Under_<price>.xlsx`.

### Stage 4: `multibagger_extractor.py`
Reads the Stage 3 Excel output and scores each candidate out of **100 points** across 5 pillars:
- **Earnings & Margin Acceleration (30 pts):** YoY Sales, PAT growth, and OPM expansion (bps)
- **Cash Flow & Capital Efficiency (25 pts):** 3Y CFO-to-PAT conversion, ROCE, and Z-Score momentum
- **Smart Money & Promoter Conviction (25 pts):** Promoter buying, FII/DII accumulation, and pledge penalties
- **Balance Sheet De-leveraging (10 pts):** Zero debt or ≥15% YoY debt reduction
- **Stage-2 Trend & Consistency (10 pts):** Price above 200-day EMA and 12Q Z-Score consistency

Filters out potential value traps (high pledge or weak cash conversion) and exports `Potential_Multibaggers_Under_<price>.xlsx`.

## Installation & Usage

```bash
pip install -r requirements.txt

# Step 1: Run the Altman Z-Score screener
python altman_screener.py

# Step 2: Run the Multibagger catalyst scorer on the generated Excel file
python multibagger_extractor.py

This project is for educational and quantitative research purposes only and does not constitute investment advice.
