# Marc 5 v4.0 — Streamlined Indian Equity & IPO Decision Engine (NSE/BSE)

End-to-end Python 3.10+ quantitative research and execution-disciplined decision system focused exclusively on **Indian NSE/BSE equities** across three pillars:

1. **Swing Trading (2–15 Trading Days)** — Hard-gated multi-day setups with NSE F&O lot-size/margin compliance, overextension/event-risk blockers, directional indicator alignment, open-position deduplication, and explicit next-day gap/trailing-stop rules.
2. **Long-Term Investing (1–5 Years)** — Sector-relative fundamental quality, two-stage residual income / DCF / multiples valuation, promoter-pledge & surveillance screening, and Ledoit-Wolf / CVaR portfolio sizing.
3. **IPO Analysis (Mainboard & SME)** — Dedicated 5-pillar institutional scoring engine (`ipo_analyzer.py`) evaluating Valuation vs. Peers, Issue Structure/OFS & Governance, Financial Quality & Growth, QIB/NII/Retail Subscription Demand, and Advisory GMP Sanity Checks with hard red-flag gates.

*(Removed in v4.0: US Equities module `us_market.py`, fragile third-party scrapers `scrapers/optional_sources.py`, and daily-bar Intraday MIS signal cards.)*

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Live Nifty 50 run (Swing + Long-Term + IPO watchlist, IST run date)
python3 main.py --strict

# 2. Live run with custom IPO watchlist, NSE surveillance CSV & pledge CSV
python3 main.py --ipo-csv data/ipos_watchlist.csv --surveillance-csv REG_IND.csv --pledge-csv pledge.csv --strict

# 3. Offline verification run using fictional SAMPLE_* equity & IPO fixtures
python3 main.py --demo --strict

# 4. Evaluate net-of-cost forward returns on stored historical signals
python3 main.py --evaluate-outcomes

# 5. Technical walk-forward baseline vs. equal-weight universe
python3 main.py --backtest
```

## Automatic Mode — calculations & reports with no manual run

`scheduler.py` (stdlib only, no new dependency) runs the full pipeline — ETL, Gate A,
scoring/ranking, Gate B, portfolio/IPO, HTML+Markdown report — on schedule:

```bash
python3 scheduler.py --install   # systemd user service: starts now + on boot, Mon–Fri
python3 scheduler.py --status    # next run, recent runs, latest report
python3 scheduler.py --now       # force one run immediately (live; --demo for offline fixtures)
python3 scheduler.py --uninstall # stop + remove the service (state/reports kept)
```

- Slots (IST, NSE trading days only — weekends/`data/nse_holidays.json` holidays skipped):
  `08:45` pre-market and `16:30` post-close. Override with `--times 16:30`.
- Once per slot per day; a missed slot catches up on next start; failures retry after
  20 min (max 3 attempts/slot/day, `--retry-minutes`/`--max-attempts`).
- Newest report is always at `reports/latest.html` / `latest.md`; dated reports stay in `reports/`.
- State: `logs/auto_state.json` · run logs: `logs/auto_<date>.log` · scheduler log: `logs/scheduler.log`.
- No systemd? Cron works too: `30 16 * * 1-5 cd /path/to/trade-wizard-v4 && .venv/bin/python scheduler.py --once`
  (the `--once` + calendar + state checks make duplicate ticks harmless). Extra `main.py`
  flags go after `--`: `python3 scheduler.py --now -- --universe nifty100`.
- The GitHub Actions workflow (`.github/workflows/daily_report.yml`, 16:30 IST) still works
  as the cloud/hosted variant. Prefer the local scheduler over `main.py --loop-seconds`,
  which re-scrapes every 60s even on holidays.

## Key Reliability Upgrades in v4.0

- **Hard Overextension & News-Spike Blocker (`ranker.py`, `config.py`)**: Automatically blocks Swing BUY signals when `chart_verdict == CAUTION_OVEREXTENDED`, 1-day jump exceeds `+6.0%`, `RSI(14) > 72.0`, or 20D VWAP Z-score exceeds `2.2` — preventing chasing parabolic single-day spikes.
- **Index Rebalancing & Macro Event Blocker (`data/event_calendar.json`, `etl.py`, `ranker.py`)**: Blocks Swing BUY/SELL signals during active index rebalancing windows (e.g., BSE Sensex / Nifty / FTSE), earnings windows, and macro event dates.
- **Strict Directional Alignment (`ranker.py`)**: Blocks Swing BUY when `-DI > +DI` (with `ADX >= 20`), Supertrend is `BEARISH`, MACD histogram is negative, or price is below `EMA20`. Blocks Swing SELL unless trend is strictly `Downtrend` with non-bullish Supertrend and `-DI >= +DI`.
- **Active Open-Position Deduplication & Portfolio Cap (`ranker.py`)**: Queries `signal_outcomes` for active `OPEN` Swing trades before emitting new signals, preventing repeated duplicate entries on consecutive days and capping concurrent open Swing positions at `5`.
- **NSE F&O Lot-Size & Margin Compliance (`scrapers/nse_bhavcopy.py`, `ranker.py`)**: Parses real current-month contract lot sizes from NSE `fo_mktlots.csv`, computes contract notional and estimated `22%` SPAN+exposure margin on Swing SELL ideas, and marks non-F&O or F&O-banned stocks strictly as `EXIT LONG ONLY` (`qty = 0`).
- **Execution Guardrails on Every Swing Trade (`ranker.py`)**: Every Swing BUY/SELL embeds an explicit next-day gap invalidation price (`> 1.5%` / `> 40%` of target distance), `+1R` breakeven trailing-stop trigger, and `15`-day time-stop.
- **5-Pillar Indian IPO Analysis Engine (`ipo_analyzer.py`, `data/ipos_watchlist.csv`)**: Scores Mainboard and SME IPOs (`0–100`) across Valuation vs. Peers (`30%`), Issue Structure/OFS & Governance (`25%`), Financial Quality & Growth (`25%`), Institutional/Retail Subscription Demand (`15%`), and Advisory GMP Sanity (`5%`), surfacing hard risk flags (loss-making, negative OCF, `>75%` OFS cash-out, `>1.5x` peer P/E, weak QIB `<1x`, SME illiquidity) and actionable verdicts (`SUBSCRIBE (Long-Term + Listing)`, `SUBSCRIBE (Listing Gain Only)`, `APPLY WITH CAUTION`, `AVOID`).
- **Gate A & Gate B Integrity Checks (`validator.py`, `audit_gate.py`)**: Two-step data verification plus an 8-check standalone pre-report consistency audit (`PASSED` / `PASSED_WITH_MINOR_NOTES` / `REVIEW_REQUIRED` / `FAILED`).

## Important Risk & Reliability Notice

All scoring math, data-freshness checks, F&O lot-size rules, and risk gates are unit-tested (`47` automated tests), **but no quantitative model can guarantee 100% accuracy in live markets** due to overnight gaps, unexpected news, and regime shifts. Before deploying live capital:
1. Run `python3 main.py --backtest` over multi-year history.
2. Track at least **30 closed signals** via `python3 main.py --evaluate-outcomes` in paper/small-size mode.
3. Supply official NSE surveillance (`--surveillance-csv`) and shareholding pledge (`--pledge-csv`) files when available, and update `data/event_calendar.json` before major index rebalancing or RBI/Budget dates.

*Strictly for personal quantitative research and educational use; not SEBI-registered investment advice.*

## Testing

```bash
python3 -m pytest -v
```
