# Marc 5 — Indian Equity Quantitative Research Pipeline (v2.3 — Research Only)

End-to-end Python 3.10+ quantitative research pipeline for Indian equities (NSE/BSE) covering multi-source ETL, two-step data verification (**Gate A**), orthogonalized fundamental/valuation/technical analysis, multi-timeframe chart analysis (**Phase 3.5**), confidence-shrunk horizon ranking (**Phase 4**), net-of-cost forward-return tracking (`signal_outcomes`), technical walk-forward baseline testing (`backtest.py`), an 8-check internal pre-report consistency check (**Gate B**), and auto-escaped HTML/Markdown reports (**Phase 5**).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Live Nifty 50 run (default mode — real NSE/BSE data, IST run date)
python3 main.py --strict

# 2. Live run with official NSE REG_IND surveillance CSV & BSE/NSE pledge CSV
python3 main.py --surveillance-csv REG_IND041226.csv --pledge-csv pledge_q2.csv --strict

# 3. Offline verification run using strictly fictional SAMPLE_* fixtures
python3 main.py --demo --strict

# 4. Evaluate net-of-cost forward returns on stored historical signals
python3 main.py --evaluate-outcomes

# 5. Technical-only walk-forward baseline vs. equal-weight universe
python3 main.py --backtest
```

## Key Safeguards in v2.3

- **Split / Bonus / Dividend Seam Detection (`etl.py`)**: Incremental `yfinance` refreshes compare overlapping adjusted closes against stored SQL bars. Any overlap discrepancy `> 0.25%` fetches the full **5-year** adjusted series *first* (keeping existing history intact if the re-pull fails), atomically replaces `ohlcv_daily`, and rescales historical `horizon_rankings` price levels.
- **Live NSE F&O & Ban-List Auto-Loader (`scrapers/nse_bhavcopy.py`)**: Automatically pulls `fo_mktlots.csv` (F&O eligibility) and `fo_secban.csv` (daily MWPL F&O ban list) from `nsearchives.nseindia.com`, plus parses official `REG_INDDDMMYY.csv` surveillance files via `--surveillance-csv` and exchange shareholding pledge exports via `--pledge-csv`.
- **Honest `NOT_CHECKED` States (`audit_gate.py`)**: Renamed honestly to **Gate B: Pre-Report Internal Consistency Check** with standalone reference math (decoupled from `ranker.py`). When `ASM/GSM/T2T`, F&O ban, earnings/ex-dates, or promoter pledge feeds are absent, Check 6 reports **`NOT_CHECKED`** and **escalates overall Gate B status to `REVIEW_REQUIRED`** instead of passing silently.
- **Realistic Forward-Return Tracker (`tracker.py`)**:
  - `INTRADAY` signals expire on **1 trading bar** (never 20 daily bars).
  - Pre-market runs (`session_timing = 'PRE_MARKET'`) start evaluation at `date >= signal_date` (no off-by-one skip of the first live session); post-close runs start at `date > signal_date`.
  - All returns and R-multiples are **net of round-trip costs** (`0.10%` intraday, `0.30%` swing).
  - Normalizes stored signal levels automatically after splits/bonuses via anchor-bar ratio; uses **next-bar OPEN entry** (marking Day-0 gap-invalidated opens `SKIPPED_GAP_OPEN`); fills Day 2+ overnight gap-through stops at the **worse opening price**.
  - Reports equal-weight universe 20D baseline and warns when closed sample size `< 30`.
- **Back-Dated Replay Look-Ahead Guard (`main.py`)**: Historical `--run-date` runs operate **strictly read-only** against stored SQL snapshots (never scraping today's data or overwriting past `fetch_date` rows), exiting `4` if zero snapshots exist unless `--allow-replay-lookahead` is passed.
- **Accurate Screener Financial Parsing (`scrapers/screener.py`)**:
  - Strict 2-hour cache TTL (not hardcoded 24h) plus live P/E, PEG, and P/B recomputation against the freshest CMP.
  - Free cash flow uses **strict capex lines only** (`fixed assets purchased` / `capital expenditure`) — never falls back to total investing cash flow.
  - Net Debt / EBITDA aligns the annual balance sheet with the **latest annual (non-TTM)** operating profit.
  - Emits a `CRITICAL` **layout-change alarm** after 3 consecutive HTTP 200 pages missing `id="top-ratios"`.
- **Honest Bank Scoring Note**: Screener free HTML pages auto-populate **`ROE`, `GNPA %`, and `NNPA %`** for banks. **`NIM %`, `CASA %`, and `CAR %`** remain `None` unless supplied via a separate feed/override; the report discloses this explicitly on bank cards.
- **Two-Stage Residual Income Valuation (`analyzer.py`)**: Textbook Edwards-Bell-Ohlson 2-stage model where `ROE == CoE` yields `P/B == 1.00` for any growth rate, `ROE < CoE` yields `P/B < 1.00`, and excess ROE fades over 5 years (`median_pe_5y` is optional and defaults to `None` on static Screener HTML).
- **Word-Boundary Sector Classification (`scrapers/normalize.py`)**: Uses regex word boundaries so substrings like `"rta"` in `"entertainment"`, `"ports"` in `"exports"`, or `"oil"` in `"toiletries"` never misclassify companies.
- **Tighter Abort Limit & Visibility**: Ingestion aborts above **`20%` ticker failures** (exit code `3`), and any missing/failed tickers are printed in a top warning banner in the report.
- **Phase 3.5 Chart Adjustment**: Strictly **advisory** by default (even with `--chart-all`). Pass `--chart-all --experimental-chart-score` only to test unvalidated numeric score adjustments.
- **Atomic SQLite Backups**: Pass `--backup-db backups/eq.db` for online backup via `sqlite3.Connection.backup()`.

## Gate B — The 8 Internal Consistency Checks

1. **Holiday Calendar Coverage** — Checks `data/nse_holidays.json` (`confirmed` / `tentative` / `missing`) and warns within 30 days of year-end.
2. **Universe Coverage, Ingestion Health & Layout Alarm** — Enforces `>= 60%` active ranked coverage, surfaces missing tickers, and escalates scraper layout alarms.
3. **Market-Session & Fundamental Freshness** — Confirms 100% of active stocks match the expected last live NSE trading session and flags aged quarterly filings (`>240d`).
4. **Score & Shrinkage Reconciliation** — Recomputes `shrink_factor`, shrunk pillars, and `composite_score` via standalone reference formulas (`±0.03`).
5. **Net After-Cost Levels & Exclusivity** — Recomputes net R:R after costs independently, verifies `SL / Entry / Target` ordering, zero overlap, and strictly `NULL` `WATCH` levels.
6. **Disqualifiers & Exchange Flags** — Verifies volume, turnover, pledge, sector-aware leverage, OCF, surveillance exclusion, and Long-Term `CORE_INVEST` rules; outputs **`NOT_CHECKED`** if exchange flag or pledge feeds were absent.
7. **Phase 3.5 Charts & Fallbacks** — Confirms rendered PNGs (`>5 KB`) and discloses `1D (Fallback)` and live `15m` candle lag (`>30m`).
8. **Valuation Label Consistency** — Standalone threshold verification against `config.py` (`>= 62.0` Undervalued / `>= 38.0` Fairly Valued).


## Marc 5 v2.3 Additions (Phases 1–3)

- **Strict Rolling Indicator Warmups (`analyzer.py`, `backtest.py`)**: `SMA 200` enforces `min_periods=200` (requires `>= 200` valid historical bars before applying the filter); `SMA 50=50`, `SMA 20=20`, `EMA 20=20`, `EMA 50=50`, `avg_vol_20=20`, `intra_rng_14=14`.
- **Centralised IST Dates (`nse_calendar.py`, `scrapers/*`)**: Removed all independent `date.today()` / naive `datetime.now()` calls across scrapers; authoritative `as_of` date flows through ETL into NSE & BSE clients.
- **Itemised Indian Statutory Costs (`costs.py`)**: Models brokerage, STT, NSE exchange transaction fee, SEBI turnover charge, stamp duty, 18% GST, and slippage for both `INTRADAY` and `SWING` (delivery CNC).
- **Advanced Backtesting & Validation (`backtest.py`)**: Adds CAGR, Maximum Drawdown (MDD), Sharpe, Sortino, Win/Loss ratio, Avg Win/Loss %, Avg Hold Days, Exposure-Adjusted returns, NIFTY 50 / NIFTY 500 tracking error & Information Ratio, score quartile monotonicity + Spearman rank IC, Bull/Bear/Sideways regime splits, optional point-in-time constituent CSV (`--constituents-csv`), and expanding train/test walk-forward validation.
- **Portfolio Construction & Risk Engine (`portfolio.py`)**: Inverse-volatility position sizing with hard stock (`15%`) and sector (`30%`) caps, pairwise correlation matrix + high-correlation alerts (`|r| >= 0.75`), covariance volatility, historical MDD, 1D/10D `95%`/`99%` VaR, `95%` CVaR, ATR Chandelier trailing stop-losses, beta-scaled market stress tests (`-5% / -10% / -20%`), and rebalancing deltas (`--current-holdings-csv`).
- **Hardened Webhooks & Audit Trail (`main.py`, `db.py` schema v5)**: `response.raise_for_status()`, exponential backoff retries (3 attempts), timeout/connection error safety, `logs/webhook_audit.jsonl`, within-sector ranks (`sector_rank`/`sector_peer_count`), incomplete-data `BUY` guard (`conf >= 70` & `completeness >= 70`), and `model_runs` version/parameter log.

## Known Limitations & Honest Disclosure

- **Hand-picked weights are unvalidated out-of-the-box**: Scoring weights, RSI bands, and ATR multiples (`0.45x` intraday, `1.4x` swing) are sensible starting priors, **not** empirically proven alpha. Run `python3 main.py --backtest` across multi-year history and accumulate `>= 30` closed live signals in `signal_outcomes` before trusting any threshold.
- **Intraday setups use daily bars before market open**: On pre-market runs, `gap_pct` measures the *prior* completed session's gap. Reports display a prominent **"STALE AFTER 09:15 IST OPEN"** banner.
- **SQLite compatibility shim**: `db.py` uses a single shared SQL DDL for SQLAlchemy 2.0 (SQLite & PostgreSQL) with a minimal stdlib `sqlite3` shim for offline environments without SQLAlchemy.
- **2027 NSE Holiday Calendar**: 2026 reflects official NSE circulars; 2027 reflects 10 tentative weekday closures pending NSE's official 2027 circular.
- **Regulatory & ToS Notice**: Strictly for **personal educational and quantitative research**. Not investment advice or a research report under SEBI (Research Analysts) Regulations, 2014. Publicly distributing or monetizing BUY/SELL calls in India requires applicable SEBI registration. Free scrapers remain subject to site Terms of Service; use licensed exchange or broker APIs for commercial or automated execution.

## Testing

```bash
pytest -v
# or stdlib runner:
python3 -m unittest discover -s tests -v
```
