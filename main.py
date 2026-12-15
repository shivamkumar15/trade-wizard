"""CLI entrypoint for the Indian Equity Quantitative Research Pipeline (v3.0).

Orchestrates:
    Phase 1   — Normalized SQL DB (SQLAlchemy 2.0 + versioned schema v3 + bulk upserts + atomic backup)
    Phase 2   — Modular ETL with split/bonus overlap seam detection, live NSE F&O & ban-list auto-load,
                non-circular price provenance, checkpoint/resume & 20% ingestion abort guardrail
    Gate A    — Two-Step Data Verification strictly scoped to this run's universe & filing freshness
    Phase 3   — Orthogonalized 4-pillar analysis, sector-relative blend, two-stage H-model P/B & Regime
    Phase 3.5 — Multi-Timeframe Chart Analysis (advisory by default; `--experimental-chart-score` to alter ranks)
    Phase 4   — Confidence-shrunk composite scoring, sector caps, net after-cost trade levels,
                zero forced Sell quota backfill, Intraday/Swing/Long-Term horizon lists
    Tracker   — Net-of-cost forward-return evaluation (1-bar intraday, gap-realistic stops, sample-size warning)
    Gate B    — Pre-Report Internal Consistency Check (8 checks, standalone reference math, `NOT_CHECKED` states)
    Phase 5   — Auto-escaped HTML + Markdown Research-Only Reports

Exit codes:
    0 — Success (or non-strict run)
    2 — Gate B `FAILED_AUDIT` under `--strict`
    3 — Phase 2 ingestion aborted (>20% universe failed)
    4 — Historical `--run-date` replay blocked due to missing point-in-time fundamental snapshots
        (pass `--allow-replay-lookahead` to override with visible report warning)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path

import requests

from analyzer import EquityAnalysisEngine, detect_market_regime
from audit_gate import FinalAuditGate
from backtest import run_walk_forward_baseline
from chart_analyst import LiveChartAnalyst
from config import PipelineConfig
from db import DatabaseManager
from etl import EquityETLPipeline
from nse_calendar import MarketSessionInfo, resolve_market_session, today_ist
from portfolio import PortfolioRiskEngine, load_current_holdings_csv
from ranker import RankingEngine
from report_generator import ReportGenerator
from us_market import USMarketAnalyzer
from tracker import SignalOutcomeTracker


def _configure_logging(log_dir: Path, level_name: str, run_date: str) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    lvl = getattr(logging, level_name.upper(), logging.INFO)
    fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / f"pipeline_{run_date}.log", encoding="utf-8"),
    ]
    logging.basicConfig(level=lvl, format=fmt, handlers=handlers, force=True)


def _send_webhook_alert(
    webhook_url: str,
    title: str,
    body: str,
    *,
    audit_log_path: Path | None = None,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    timeout_s: float = 10.0,
) -> bool:
    """Deliver webhook alert with raise_for_status(), retries, timeout safety & JSONL audit trail."""
    if not webhook_url:
        return False
    log = logging.getLogger("webhook")
    payload = {"text": f"[{title}] {body}"}
    last_err: str | None = None
    status_code: int | None = None
    ok = False
    for attempt in range(1, max(1, max_retries) + 1):
        try:
            resp = requests.post(webhook_url, json=payload, timeout=timeout_s)
            status_code = resp.status_code
            resp.raise_for_status()
            ok = True
            log.info("Webhook alert delivered (%s, HTTP %s, attempt %d/%d).", title, status_code, attempt, max_retries)
            break
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError, requests.RequestException) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            log.warning("Webhook delivery failed (%s, attempt %d/%d): %s", title, attempt, max_retries, last_err)
            if attempt < max_retries:
                time.sleep(backoff_base ** (attempt - 1))
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            log.error("Unexpected webhook error (non-fatal): %s", last_err)
            break

    if audit_log_path is not None:
        try:
            audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "title": title,
                "success": ok,
                "status_code": status_code,
                "error": last_err,
            }
            with audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError as exc:
            log.warning("Could not write webhook audit trail: %s", exc)
    return ok


def _derive_session_timing(session: MarketSessionInfo) -> str:
    if session.is_historical_replay:
        return "REPLAY"
    if session.is_live:
        return "LIVE"
    if session.is_preopen or "Pre-Market" in session.session_label:
        return "PRE_MARKET"
    return "POST_CLOSE"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="indian-equity-pipeline",
        description="End-to-end Indian Equities (NSE/BSE) Quantitative Research Pipeline v3.1 (Research Only)",
    )
    p.add_argument("--demo", action="store_true", help="Run offline with strictly fictional SAMPLE_* test fixtures.")
    p.add_argument(
        "--universe",
        default="nifty50",
        choices=("nifty50", "niftynext50", "nifty100", "nifty200", "midcap150", "smallcap250", "nifty500"),
        help="NSE index constituent universe (default: nifty50).",
    )
    p.add_argument("--watchlist", type=Path, default=None, help="Custom CSV watchlist path (overrides --universe).")
    p.add_argument("--flags-csv", type=Path, default=None, help="Optional India F&O / ASM / event-risk override CSV.")
    p.add_argument("--surveillance-csv", type=Path, default=None, help="Optional official NSE REG_INDDDMMYY.csv surveillance file.")
    p.add_argument("--pledge-csv", type=Path, default=None, help="Optional exchange shareholding-pattern promoter pledge CSV.")
    p.add_argument("--limit", type=int, default=None, help="Limit number of tickers processed in this run.")
    p.add_argument("--top-n", type=int, default=10, help="Number of Master Leaderboard stocks (default: 10).")
    p.add_argument(
        "--run-date",
        default=None,
        help="As-of date in YYYY-MM-DD (IST default: today in Asia/Kolkata; past date requires dated snapshots).",
    )
    p.add_argument(
        "--allow-replay-lookahead",
        action="store_true",
        help="Allow back-dated --run-date replay even when dated historical fundamentals are missing (adds report warning).",
    )
    p.add_argument("--db-url", default=None, help="SQLAlchemy DB URL (overrides DATABASE_URL env var).")
    p.add_argument("--backup-db", type=Path, default=None, help="Write an atomic online backup of SQLite DB before exiting.")
    p.add_argument("--output-dir", type=Path, default=None, help="Directory for generated HTML/MD reports.")
    p.add_argument("--report-stem", default=None, help="Output filename stem (default: equity_report_<run_date>).")
    p.add_argument("--enrich-optional", action="store_true", help="Enable optional Trendlyne/Moneycontrol/TradingView adapters.")
    p.add_argument(
        "--chart-all",
        action="store_true",
        help="Inspect Phase 3.5 charts across ALL eligible stocks (advisory unless --experimental-chart-score is also passed).",
    )
    p.add_argument(
        "--experimental-chart-score",
        action="store_true",
        help="EXPERIMENTAL: Allow unvalidated Phase 3.5 chart adjustment to modify numeric scores (requires --chart-all).",
    )
    p.add_argument("--use-gemini-vision", action="store_true", help="Attach optional Gemini Vision commentary (requires GEMINI_API_KEY).")
    p.add_argument(
        "--require-pledge-data",
        action="store_true",
        help="Fail closed: hard-disqualify stocks whose promoter pledging %% is unavailable.",
    )
    p.add_argument("--rf-rate", type=float, default=None, help="Override risk-free rate %% (default: 6.8%% 10Y G-Sec).")
    p.add_argument("--equity-risk-premium", type=float, default=None, help="Override equity risk premium %% (default: 5.2%%).")
    p.add_argument("--ta-backend", choices=("numpy", "pandas-ta"), default="numpy", help="Technical indicator engine.")
    p.add_argument("--no-cache", action="store_true", help="Disable HTTP disk response cache.")
    p.add_argument("--resume", action="store_true", help="Resume interrupted live ingestion from checkpoint.")
    p.add_argument(
        "--evaluate-outcomes",
        action="store_true",
        help="Only evaluate forward returns on historical `horizon_rankings` in DB and exit.",
    )
    p.add_argument("--constituents-csv", type=Path, default=None, help="Optional point-in-time index constituents CSV for --backtest.")
    p.add_argument("--portfolio-capital", type=float, default=1_000_000.0, help="Reference portfolio capital in INR for risk sizing (default: ₹10L).")
    p.add_argument("--current-holdings-csv", type=Path, default=None, help="Optional current holdings CSV for rebalancing deltas.")
    p.add_argument(
        "--backtest",
        action="store_true",
        help="Run technical-only walk-forward baseline backtest on stored SQL OHLCV and exit.",
    )
    p.add_argument("--alert-webhook", default=None, help="Optional webhook URL notified on FAILED_AUDIT or ingest abort.")
    p.add_argument("--strict", action="store_true", help="Exit with code 2 if Gate B status is FAILED_AUDIT.")
    p.add_argument("--no-us", action="store_true", help="Skip US Equities tab analysis (enabled by default).")
    p.add_argument("--us-tickers", default=None, help="Comma-separated US tickers override (e.g. AAPL,MSFT,NVDA).")
    p.add_argument("--loop-seconds", type=int, default=0, help="Local continuous refresh loop interval in seconds (safe floor: 60s for free feeds; 1s streaming requires broker WebSockets).")
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def run_pipeline(args: argparse.Namespace) -> int:
    run_date = args.run_date or today_ist().isoformat()

    cfg = PipelineConfig()
    if args.db_url:
        cfg.db = replace(cfg.db, url=args.db_url)
    if args.output_dir:
        cfg.report_dir = args.output_dir
        cfg.chart_dir = args.output_dir / "charts"
    if args.flags_csv:
        cfg.flags_csv = args.flags_csv
    if args.surveillance_csv:
        cfg.surveillance_csv = args.surveillance_csv
    if args.pledge_csv:
        cfg.pledge_csv = args.pledge_csv
    if args.no_cache:
        cfg.scraping = replace(cfg.scraping, enable_disk_cache=False)
    if args.alert_webhook:
        cfg.alert_webhook_url = args.alert_webhook

    analysis_updates: dict[str, object] = {
        "chart_score_mode": "uniform" if args.chart_all else "advisory",
        "experimental_chart_score": bool(args.experimental_chart_score),
        "use_gemini_vision": bool(args.use_gemini_vision),
        "ta_backend": args.ta_backend,
    }
    if args.rf_rate is not None:
        analysis_updates["risk_free_rate_pct"] = float(args.rf_rate)
    if args.equity_risk_premium is not None:
        analysis_updates["equity_risk_premium_pct"] = float(args.equity_risk_premium)
    cfg.analysis = replace(cfg.analysis, **analysis_updates)

    cfg.scoring = replace(
        cfg.scoring,
        top_n_master=max(1, int(args.top_n)),
        require_pledge_data=bool(args.require_pledge_data),
    )

    cfg.ensure_dirs()
    _configure_logging(cfg.log_dir, args.log_level, run_date)
    log = logging.getLogger("main")

    db = DatabaseManager(cfg.db.url, echo=cfg.db.echo, bulk_chunk_size=cfg.db.bulk_chunk_size)
    try:
        if args.evaluate_outcomes:
            tracker = SignalOutcomeTracker(
                db,
                cost_intraday_pct=cfg.scoring.roundtrip_cost_intraday_pct,
                cost_swing_pct=cfg.scoring.roundtrip_cost_swing_pct,
                min_sample_size=cfg.scoring.min_tracker_sample_size,
            )
            res = tracker.evaluate_all(as_of_date=run_date)
            print(json.dumps(res["summary"], indent=2))
            return 0

        if args.backtest:
            bt = run_walk_forward_baseline(
                db,
                top_k=5,
                hold_bars=20,
                step_bars=20,
                risk_free_rate_pct=cfg.analysis.risk_free_rate_pct,
                scoring_cfg=cfg.scoring,
                constituents_csv=args.constituents_csv,
            )
            print(json.dumps({k: v for k, v in bt.items() if k != "rows"}, indent=2))
            return 0

        prelim_session = resolve_market_session(
            as_of_date=run_date,
            holidays_file=cfg.holidays_file,
            lookahead_warn_days=cfg.validation.calendar_lookahead_warn_days,
        )

        # Look-ahead bias guard on back-dated --run-date live replays!
        replay_lookahead_warning = False
        if prelim_session.is_historical_replay and not args.demo:
            dated_count = db.has_fundamentals_on_or_before(run_date)
            if dated_count == 0:
                if not args.allow_replay_lookahead:
                    log.error(
                        "BLOCKED: Back-dated --run-date %s has 0 stored fundamental snapshots with fetch_date <= %s. "
                        "Live scraping would inject TODAY'S fundamentals backward (look-ahead bias). "
                        "Store historical snapshots first or pass --allow-replay-lookahead to run with a warning banner.",
                        run_date,
                        run_date,
                    )
                    return 4
                replay_lookahead_warning = True
                log.warning(
                    "LOOK-AHEAD OVERRIDE ACTIVE (--allow-replay-lookahead): using current fundamentals on %s.",
                    run_date,
                )

        log.info(
            "Pipeline v3.1 start | run_date=%s (IST) | session=%s | expected_ohlcv=%s | replay=%s",
            run_date,
            prelim_session.session_label,
            prelim_session.expected_ohlcv_date.isoformat(),
            prelim_session.is_historical_replay,
        )
        if prelim_session.calendar_coverage.warning:
            log.warning("Calendar coverage notice: %s", prelim_session.calendar_coverage.warning)

        db.clear_run_tables(run_date)

        # Phase 2: ETL (strict READ-ONLY snapshot path on historical replay — never overwrites DB!)
        etl = EquityETLPipeline(cfg, db)
        if prelim_session.is_historical_replay and not args.demo:
            etl_meta = etl.run_replay_readonly(
                run_date=run_date,
                expected_ohlcv_date=prelim_session.expected_ohlcv_date.isoformat(),
                limit=args.limit,
                allow_lookahead=replay_lookahead_warning,
            )
        else:
            etl_meta = etl.run(
                run_date=run_date,
                universe=args.universe,
                watchlist_csv=args.watchlist,
                limit=args.limit,
                demo=bool(args.demo),
                enable_optional_adapters=bool(args.enrich_optional),
                anchor_session_date=prelim_session.expected_ohlcv_date.isoformat(),
                resume=bool(args.resume),
            )
        if etl_meta.get("aborted"):
            msg = (
                f"Ingestion aborted for {run_date}: "
                f"{len(etl_meta['failed_tickers'])}/{len(etl_meta['requested_tickers'])} tickers failed "
                f"(limit {cfg.scraping.max_ingest_failure_ratio*100:.0f}%)."
            )
            log.error(msg)
            _send_webhook_alert(cfg.alert_webhook_url, "PIPELINE ABORTED", msg, audit_log_path=cfg.log_dir / "webhook_audit.jsonl")
            return 3

        session_info = resolve_market_session(
            as_of_date=run_date,
            holidays_file=cfg.holidays_file,
            observed_benchmark_date=etl_meta.get("observed_benchmark_date"),
            observed_bhavcopy_date=etl_meta.get("observed_bhavcopy_date"),
            lookahead_warn_days=cfg.validation.calendar_lookahead_warn_days,
        )
        expected_iso = session_info.expected_ohlcv_date.isoformat()
        as_of_cutoff = expected_iso if session_info.is_historical_replay else None
        session_timing = _derive_session_timing(session_info)
        run_tickers = list(etl_meta["tickers"])

        # Gate A: Two-Step Data Verification (STRICTLY scoped to `run_tickers`)
        from validator import DataVerificationGate

        gate_a = DataVerificationGate(
            cfg.validation,
            db,
            holidays_file=cfg.holidays_file,
            max_pledge_pct=cfg.scoring.max_promoter_pledge_pct,
        )
        fund_as_of = today_ist().isoformat() if replay_lookahead_warning else run_date
        audit_df = gate_a.run(
            run_date=run_date,
            expected_session_date=expected_iso,
            tickers=run_tickers,
            expected_bhavcopy_date=session_info.expected_bhavcopy_date.isoformat(),
            market_is_live=session_info.is_live and not args.demo,
            as_of_cutoff=as_of_cutoff,
            fund_as_of_date=fund_as_of,
        )

        # Phase 3: Analysis & Market-Regime Classifier
        bench_df = etl_meta["benchmark_df"]
        if as_of_cutoff and bench_df is not None and not bench_df.empty:
            bench_df = bench_df[bench_df["date"] <= as_of_cutoff].copy()
        regime = detect_market_regime(bench_df, etl_meta.get("vix_latest"))
        log.info("Market regime: %s (size=%.2fx, buy_adj=%+.1f)", regime.label, regime.size_multiplier, regime.buy_score_adj)

        analyzer = EquityAnalysisEngine(cfg.analysis, db)
        analytics = analyzer.run(
            run_date=run_date,
            tickers=run_tickers,
            benchmark_df=bench_df,
            audit_df=audit_df,
            as_of_cutoff=as_of_cutoff,
            fund_as_of_date=fund_as_of,
        )

        # Phase 3.5: Multi-Timeframe Chart Analysis
        chart_analyst = LiveChartAnalyst(
            cfg.analysis,
            cfg.scoring,
            db,
            etl.yf,
            cfg.chart_dir,
            max_intraday_lag_minutes=cfg.validation.max_intraday_lag_minutes,
        )
        chart_rows = chart_analyst.run(
            run_date=run_date,
            analytics=analytics,
            demo=bool(args.demo),
            latest_session_date=expected_iso,
            is_historical_replay=session_info.is_historical_replay,
            as_of_cutoff=as_of_cutoff,
        )

        # Phase 4: Ranking & Horizon Lists
        ranker = RankingEngine(cfg.scoring, db)
        ranking_bundle = ranker.run(
            run_date=run_date,
            analytics=analytics,
            audit_df=audit_df,
            chart_rows=chart_rows,
            regime=regime,
            session_timing=session_timing,
        )

        # Forward-Return Signal Outcome Tracker (net of costs, 1-bar intraday, gap-realistic stops)
        tracker = SignalOutcomeTracker(
            db,
            cost_intraday_pct=cfg.scoring.roundtrip_cost_intraday_pct,
            cost_swing_pct=cfg.scoring.roundtrip_cost_swing_pct,
            min_sample_size=cfg.scoring.min_tracker_sample_size,
        )
        outcome_bundle = tracker.evaluate_all(as_of_date=expected_iso, benchmark_df=bench_df)

        # Gate B: Pre-Report Internal Consistency Check (8 checks, standalone reference math)
        gate_b = FinalAuditGate(cfg)
        audit_summary = gate_b.run(
            requested_tickers=etl_meta["requested_tickers"],
            failed_tickers=etl_meta["failed_tickers"],
            analytics=analytics,
            audit_df=audit_df,
            chart_rows=chart_rows,
            ranking_bundle=ranking_bundle,
            session_info=session_info,
            data_coverage=etl_meta.get("data_coverage"),
            layout_warnings=etl_meta.get("layout_warnings"),
        )

        # Phase 3 Portfolio Construction & Risk Diagnostics (capped inverse-vol + VaR/CVaR/stress)
        cur_hold = load_current_holdings_csv(args.current_holdings_csv) if args.current_holdings_csv else None
        port_engine = PortfolioRiskEngine(db, capital_inr=max(10_000.0, float(args.portfolio_capital)))
        portfolio_bundle = port_engine.build_portfolio(
            top_master=ranking_bundle.get("top_master", []),
            analytics=analytics,
            benchmark_df=bench_df,
            as_of_cutoff=as_of_cutoff,
            current_holdings=cur_hold,
        )

        # Record model run metadata for reproducibility & audit trail (Phase 4 #14)
        db.upsert_many(
            "model_runs",
            [
                {
                    "run_id": f"{run_date}_{uuid.uuid4().hex[:8]}",
                    "run_date": run_date,
                    "model_version": "marc5-v3.1",
                    "mode": str(etl_meta.get("mode") or "live"),
                    "params_json": json.dumps(
                        {
                            "universe": args.universe,
                            "rf_rate": cfg.analysis.risk_free_rate_pct,
                            "erp": cfg.analysis.equity_risk_premium_pct,
                            "chart_mode": cfg.analysis.chart_score_mode,
                            "experimental_chart_score": cfg.analysis.experimental_chart_score,
                            "require_pledge_data": cfg.scoring.require_pledge_data,
                            "top_n": cfg.scoring.top_n_master,
                            "portfolio_capital": float(args.portfolio_capital),
                        }
                    ),
                    "universe_count": len(etl_meta["requested_tickers"]),
                    "active_count": sum(1 for r in ranking_bundle.get("ranking_rows", []) if not r["is_disqualified"]),
                    "gate_b_status": audit_summary.overall_status,
                }
            ],
        )

        # Phase 4.5: US Equities Tab (NYSE/NASDAQ + DST-aware IST Trading Timeline)
        us_bundle: dict[str, object] | None = None
        if not getattr(args, "no_us", False):
            try:
                us_list = [t.strip().upper() for t in args.us_tickers.split(",") if t.strip()] if getattr(args, "us_tickers", None) else None
                us_bundle = USMarketAnalyzer(tickers=us_list).run(demo=bool(args.demo))
                log.info("Phase 4.5 US Market analyzed %d US equities (%s).", len(us_bundle.get("stocks") or []), us_bundle.get("source_note"))
            except Exception as exc:
                log.warning("US Market module skipped due to error: %s", exc)
                us_bundle = None

        # Phase 5: Report Generation
        news_df = db.fetch_table("news_catalysts", tickers=run_tickers)
        stem = args.report_stem or f"equity_report_{run_date}"
        reporter = ReportGenerator(cfg)
        out_files = reporter.generate(
            run_date=run_date,
            report_stem=stem,
            is_demo=bool(args.demo),
            etl_meta=etl_meta,
            session_info=session_info,
            regime=regime,
            analytics=analytics,
            audit_df=audit_df,
            chart_rows=chart_rows,
            ranking_bundle=ranking_bundle,
            audit_summary=audit_summary,
            outcome_bundle=outcome_bundle,
            news_df=news_df,
            session_timing=session_timing,
            replay_lookahead_warning=replay_lookahead_warning,
            portfolio_bundle=portfolio_bundle,
            us_bundle=us_bundle,
        )
        log.info("Reports ready: HTML=%s | MD=%s", out_files["html"], out_files["markdown"])

        if args.backup_db:
            db.backup_sqlite(args.backup_db)

        if audit_summary.overall_status == "FAILED_AUDIT":
            err_msg = f"Gate B FAILED_AUDIT on {run_date}: {'; '.join(audit_summary.errors)}"
            log.error(err_msg)
            _send_webhook_alert(cfg.alert_webhook_url, "GATE B FAILED", err_msg, audit_log_path=cfg.log_dir / "webhook_audit.jsonl")
            if args.strict:
                return 2
        return 0
    finally:
        db.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    loop_sec = int(getattr(args, "loop_seconds", 0) or 0)
    if loop_sec <= 0:
        return run_pipeline(args)
    safe_sec = max(60, loop_sec)
    if loop_sec < 60:
        print(
            f"[Marc 5] Clamping --loop-seconds={loop_sec}s to safe free-API floor of 60s "
            "(true 1-second tick updates require a broker WebSocket feed: Zerodha Kite / Dhan / Upstox / Alpaca).",
            file=sys.stderr,
        )
    cycle = 0
    while True:
        cycle += 1
        try:
            rc = run_pipeline(args)
            print(f"[Marc 5] Continuous loop cycle #{cycle} finished (rc={rc}). Next refresh in {safe_sec}s (Ctrl+C to stop).", file=sys.stderr)
        except KeyboardInterrupt:
            print("\n[Marc 5] Continuous loop stopped by user.", file=sys.stderr)
            return 0
        try:
            time.sleep(safe_sec)
        except KeyboardInterrupt:
            print("\n[Marc 5] Continuous loop stopped by user.", file=sys.stderr)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
