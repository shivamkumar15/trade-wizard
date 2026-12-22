"""Regression & integration test suite for Indian Equity Pipeline v2.0.

Compatible with both `pytest -v` and stdlib `python3 -m unittest discover -s tests -v`.
Directly tests every review finding fixed in v2.0.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from analyzer import (
    EquityAnalysisEngine,
    MarketRegime,
    detect_market_regime,
    evaluate_valuation,
    gordon_justified_pb,
    linear_scale,
    score_fundamentals_absolute,
    score_technicals_absolute,
)
from audit_gate import FinalAuditGate
from chart_analyst import LiveChartAnalyst, _scrub_secret
from config import PipelineConfig, ScoringConfig
from db import DatabaseManager
from demo_data import generate_demo_bundle
from main import main as cli_main
from nse_calendar import check_calendar_coverage, resolve_market_session
from ranker import RankingEngine, _calibrate_scores, _score_intraday_technical, compute_net_risk_reward, compute_shrink_factor, shrink_to_neutral
from report_generator import ReportGenerator
from scrapers.normalize import classify_financial_type, sanitize_http_url
from scrapers.yfinance_client import YFinanceClient
from tracker import SignalOutcomeTracker
from validator import DataVerificationGate


def _make_ohlcv(end_date: str, n_bars: int = 80, start_price: float = 100.0, slope: float = 0.25) -> list[dict]:
    dates = pd.bdate_range(end=end_date, periods=n_bars)
    rows = []
    for i, dt in enumerate(dates):
        c = round(max(10.0, start_price + slope * i), 2)
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": round(c * 0.996, 2),
                "high": round(c * 1.012, 2),
                "low": round(c * 0.988, 2),
                "close": c,
                "volume": 500_000.0,
                "nse_close": c,
                "nse_volume": 500_000.0,
                "delivery_pct": 55.0,
                "source": "test",
            }
        )
    return rows


class TestPipelineV2Fixes(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="eq_v2_test_"))
        self.db_path = self.tmpdir / "test.db"
        self.db_url = f"sqlite:///{self.db_path.as_posix()}"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # 1. Falsy zero bug (`or 50.0` / `or 1.0`)
    def test_falsy_zero_preserved_in_linear_scale_and_technicals(self) -> None:
        self.assertEqual(linear_scale(0.0, 0.7, 2.2), 0.0)
        self.assertEqual(linear_scale(0.7, 0.7, 2.2), 0.0)
        self.assertEqual(linear_scale(2.5, 0.7, 2.2, invert=True), 0.0)

        base_up = {
            "cmp": 120.0,
            "ema_20": 115.0,
            "sma_50": 110.0,
            "sma_200": 100.0,
            "rsi_14": 60.0,
            "macd": 2.0,
            "macd_signal": 1.0,
            "macd_hist": 1.0,
            "delivery_pct": 50.0,
            "relative_strength_vs_nifty": 1.05,
            "bb_status": "Inside Bands",
            "atr_pct": 2.0,
        }
        low_vol = score_technicals_absolute({**base_up, "volume_ratio": 0.4})   # linear_scale -> 0.0
        mid_vol = score_technicals_absolute({**base_up, "volume_ratio": 1.45})  # linear_scale -> 50.0
        self.assertLess(low_vol, mid_vol - 5.0, "Zero volume score must NOT silently collapse to neutral 50.0")

        base_dn = {
            **base_up,
            "cmp": 90.0,
            "rsi_14": 36.0,
            "macd": -2.0,
            "macd_signal": -1.0,
            "macd_hist": -1.0,
        }
        heavy_sell = score_technicals_absolute({**base_dn, "volume_ratio": 2.6})  # inverted -> 0.0
        avg_sell = score_technicals_absolute({**base_dn, "volume_ratio": 1.45})   # inverted -> 50.0
        self.assertLess(heavy_sell, avg_sell - 5.0, "Heavy-volume downtrend must score worse than average volume")

    # 2. DB history scoping (`--limit 5` after full ingest ranks ONLY 5)
    def test_db_history_scoping_ignores_prior_unrequested_tickers(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            full = generate_demo_bundle(run_date="2026-12-07", anchor_session_date="2026-12-04")
            db.upsert_many("companies", full["companies"])
            db.upsert_many("fundamentals", full["fundamentals"])
            db.upsert_many("ohlcv_daily", full["ohlcv_rows"])
            self.assertGreater(len(full["companies"]), 10)

            subset = [c["ticker"] for c in full["companies"][:5]]
            cfg = PipelineConfig()
            gate_a = DataVerificationGate(cfg.validation, db, holidays_file=cfg.holidays_file)
            audit_df = gate_a.run(run_date="2026-12-07", expected_session_date="2026-12-04", tickers=subset)
            self.assertEqual(set(audit_df["ticker"].tolist()), set(subset))

            eng = EquityAnalysisEngine(cfg.analysis, db)
            analytics = eng.run(
                run_date="2026-12-07",
                tickers=subset,
                benchmark_df=full["benchmark_df"],
                audit_df=audit_df,
            )
            self.assertTrue(set(analytics.keys()).issubset(set(subset)))
        finally:
            db.close()

    # 3. Missing promoter pledge fails conservatively (not 75!) & fails closed under flag
    def test_missing_pledge_penalized_and_optional_fail_closed(self) -> None:
        base_f = {
            "roce": 24.0,
            "roe": 22.0,
            "debt_to_equity": 0.2,
            "net_debt_to_ebitda": 0.1,
            "interest_coverage": 20.0,
            "revenue_cagr_3y": 14.0,
            "profit_cagr_3y": 16.0,
            "qtr_profit_yoy_pct": 12.0,
            "operating_cash_flow": 500.0,
            "free_cash_flow": 350.0,
            "fii_dii_holding_pct": 35.0,
        }
        s_zero = score_fundamentals_absolute({**base_f, "promoter_pledge_pct": 0.0}, is_lender_bfsi=False, is_cap_intensive=False)
        s_unk = score_fundamentals_absolute({**base_f, "promoter_pledge_pct": None}, is_lender_bfsi=False, is_cap_intensive=False)
        # 0% pledge gives 100 on pledge subfactor vs 40 for missing -> 0.15 * 0.65 * 60 = 5.85 pt penalty!
        self.assertAlmostEqual(s_zero - s_unk, 5.85, delta=0.15)

        # Verify --require-pledge-data disqualifies SAMPLE_NOPLEDGE end-to-end
        rc = cli_main([
            "--demo",
            "--strict",
            "--require-pledge-data",
            "--run-date", "2026-12-07",
            "--db-url", self.db_url,
            "--output-dir", str(self.tmpdir / "rep_strict_pl"),
            "--report-stem", "strict_pl",
        ])
        self.assertEqual(rc, 0)
        db = DatabaseManager(self.db_url)
        try:
            df = db.query_df(
                "SELECT is_disqualified, disqualify_reason FROM analysis_rankings WHERE ticker = 'SAMPLE_NOPLEDGE'"
            )
            self.assertEqual(len(df), 1)
            self.assertEqual(int(df["is_disqualified"].iloc[0]), 1)
            self.assertIn("pledge", str(df["disqualify_reason"].iloc[0]).lower())
        finally:
            db.close()

    # 4. Confidence shrinkage pulls low-confidence score toward 50.0
    def test_confidence_shrinkage_toward_neutral(self) -> None:
        sh_hi = compute_shrink_factor(100.0, 100.0)
        sh_lo = compute_shrink_factor(55.0, 50.0)
        self.assertEqual(sh_hi, 1.0)
        self.assertLess(sh_lo, 0.5)
        self.assertLess(shrink_to_neutral(92.0, sh_lo), 72.0)
        self.assertGreater(shrink_to_neutral(10.0, sh_lo), 28.0)

    # 4b. Perfect intraday setup scores 100; calibration stretches best->100, no-op on tiny spread
    def test_intraday_perfect_score_and_calibration(self) -> None:
        perfect = {
            "cmp": 510.0, "prev_day_high": 495.0, "prev_day_low": 486.0, "ema_20": 485.0,
            "rsi_14": 62.0, "macd_hist": 5.0, "gap_pct": 0.8, "intraday_range_14d_pct": 3.6,
            "volume_ratio": 2.2, "supertrend_dir": "BULLISH", "adx_14": 30.0,
            "plus_di_14": 30.0, "minus_di_14": 15.0, "vwap_zscore": 2.0,
            "ofi_proxy": 0.55, "corwin_schultz_bps": 8.0, "ou_half_life_days": 5.0,
            "ou_zscore": -2.0, "ttm_squeeze_status": "SQUEEZE_FIRED",
        }
        self.assertEqual(_score_intraday_technical(perfect), 100.0)
        # Missing indicators score neutral, not bearish
        sparse = {"cmp": 510.0, "prev_day_high": 495.0, "prev_day_low": 486.0}
        self.assertGreater(_score_intraday_technical(sparse), 50.0)
        self.assertEqual(_calibrate_scores([50.0, 60.0, 70.0]), [0.0, 50.0, 100.0])
        self.assertEqual(_calibrate_scores([60.0, 61.0]), [60.0, 61.0])
        self.assertEqual(_calibrate_scores([60.0, 61.0, 62.0]), [60.0, 61.0, 62.0])

    # 4c. Swing ranking follows intraday-tech blend (walk-forward winner), not just absolute tech
    def test_swing_score_uses_intraday_tech_blend(self) -> None:
        from analyzer import MarketRegime

        def _bundle(cmp_v, pdh, pdl, ema, rsi, mh, gap, vr):
            tech = {
                "cmp": cmp_v, "prev_day_high": pdh, "prev_day_low": pdl, "ema_20": ema,
                "sma_50": ema - 15.0, "rsi_14": rsi, "macd_hist": mh, "gap_pct": gap,
                "intraday_range_14d_pct": 3.0, "volume_ratio": vr, "atr_14": 10.0,
                "support_level": cmp_v - 20.0, "resistance_level": cmp_v + 20.0,
                "trend_signal": "Uptrend", "avg_volume_20d": 1_000_000.0, "avg_turnover_cr": 50.0,
            }
            row = {"fundamental_score": 60.0, "valuation_score": 60.0, "technical_score": 60.0,
                   "data_confidence": 90.0, "field_completeness_pct": 90.0, "event_risk_flag": None}
            item = {"technicals": tech, "surveillance_flag": "NONE", "is_fno_eligible": True}
            return {"item": item, "row": row, "raw_ch_adj": 0.0, "applied_chart": False, "audit": {}}

        meta = {
            "HI_F": _bundle(500.0, 495.0, 486.0, 485.0, 62.0, 2.0, 0.8, 2.2),
            "LO_F": _bundle(470.0, 495.0, 486.0, 485.0, 40.0, -2.0, -1.0, 0.8),
        }
        eng = RankingEngine(ScoringConfig(), db=None)
        regime = MarketRegime("RISK_ON_BULL", None, None, None, 15.0, 0.0, 1.0, "test")
        rows = {r["ticker"]: r for r in eng._build_swing_list("2026-12-07", meta, regime)}
        self.assertGreater(rows["HI_F"]["score"], rows["LO_F"]["score"])

    # 5. Circular same-vendor cross-check rejected (yfinance vs yfinance)
    def test_circular_same_vendor_price_check_flagged(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [{"ticker": "CIRC_TEST", "company_name": "Circular Test"}])
            db.upsert_many(
                "fundamentals",
                [
                    {
                        "ticker": "CIRC_TEST",
                        "fetch_date": "2026-12-07",
                        "latest_quarter_date": "2026-09-30",
                        "cmp": 200.0,
                        "primary_price_source": "yfinance",
                        "secondary_cmp": 200.0,
                        "secondary_source": "yfinance",
                        "pe_ratio": 18.0,
                        "pb_ratio": 3.0,
                        "roe": 18.0,
                        "roce": 20.0,
                        "debt_to_equity": 0.2,
                        "revenue_cagr_3y": 10.0,
                        "profit_cagr_3y": 12.0,
                        "opm_pct": 18.0,
                        "operating_cash_flow": 100.0,
                        "promoter_holding_pct": 55.0,
                        "promoter_pledge_pct": 0.0,
                        "source": "yfinance",
                    }
                ],
            )
            rows = _make_ohlcv("2026-12-04", 70, 180.0, 0.3)
            for r in rows:
                r["ticker"] = "CIRC_TEST"
                r["nse_close"] = None
            db.upsert_many("ohlcv_daily", rows)

            cfg = PipelineConfig()
            gate_a = DataVerificationGate(cfg.validation, db, holidays_file=cfg.holidays_file)
            aud = gate_a.run(run_date="2026-12-07", expected_session_date="2026-12-04", tickers=["CIRC_TEST"])
            self.assertEqual(int(aud["independent_price_check"].iloc[0]), 0)
            self.assertIn("circular", str(aud["warnings_json"].iloc[0]).lower())
        finally:
            db.close()

    # 6. Zero forced Sell quota backfill + NULL WATCH trade levels + net after-cost R:R
    def test_no_forced_sell_backfill_and_null_watch_levels(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            cfg = PipelineConfig()
            analytics = {}
            audit_rows = []
            for i in range(4):
                tkr = f"BULL_{i}"
                db.upsert_many("companies", [{"ticker": tkr, "company_name": f"Bull {i}", "sector": "IT"}])
                analytics[tkr] = {
                    "company_name": f"Bull {i}",
                    "sector": "IT",
                    "industry": "Software",
                    "fin_type": "NON_FIN",
                    "is_lender_bfsi": False,
                    "is_capital_intensive": False,
                    "is_asset_light": True,
                    "is_cyclical": False,
                    "is_fno_eligible": True,
                    "in_fno_ban": False,
                    "surveillance_flag": "NONE",
                    "fundamentals": {
                        "cmp": 500.0,
                        "debt_to_equity": 0.1,
                        "net_debt_to_ebitda": -0.3,
                        "interest_coverage": 40.0,
                        "operating_cash_flow": 500.0,
                        "promoter_pledge_pct": 0.0,
                    },
                    "technicals": {
                        "cmp": 500.0,
                        "prev_day_high": 495.0,
                        "prev_day_low": 486.0,
                        "gap_pct": 0.5,
                        "intraday_range_14d_pct": 2.2,
                        "ema_20": 485.0,
                        "sma_50": 470.0,
                        "sma_200": 430.0,
                        "rsi_14": 61.0 if i < 2 else 55.0,
                        "macd_hist": 1.5,
                        "atr_14": 10.0,
                        "avg_volume_20d": 1_000_000.0,
                        "avg_turnover_cr": 50.0,
                        "volume_ratio": 1.4,
                        "support_level": 480.0,
                        "resistance_level": 504.0,
                        "trend_signal": "Strong Uptrend",
                    },
                    "fundamental_score": 78.0,
                    "valuation": {
                        "valuation_score": 66.0,
                        "valuation_status": "Undervalued",
                        "valuation_justification": "Test",
                        "earnings_yield_pct": 5.5,
                        "graham_number": 300.0,
                    },
                    "technical_score": 76.0 if i < 2 else 52.0,
                }
                audit_rows.append(
                    {
                        "ticker": tkr,
                        "confidence_score": 98.0,
                        "field_completeness_pct": 100.0,
                        "pledge_status": "VERIFIED_LOW",
                    }
                )
            regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 13.5, 0.0, 1.0, "Bull")
            out = RankingEngine(cfg.scoring, db).run(
                run_date="2026-12-07",
                analytics=analytics,
                audit_df=pd.DataFrame(audit_rows),
                chart_rows=[],
                regime=regime,
            )
            self.assertEqual(len(out["intraday_sell"]), 0, "All-bullish universe must emit ZERO intraday sells")
            self.assertEqual(len(out["swing_sell"]), 0, "All-bullish universe must emit ZERO swing sells")
            for h in out["horizon_rows"]:
                if h["list_bucket"] == "WATCH":
                    self.assertIsNone(h["stop_loss_ref"])
                    self.assertIsNone(h["target_ref"])
                    self.assertIsNone(h["entry_ref"])
            # Net after-cost R:R strictly below gross R:R when cost > 0
            g_rr, n_rr, _ = compute_net_risk_reward(entry=100.0, stop_loss=98.0, target=104.0, direction="BUY", cost_pct=0.30)
            self.assertEqual(g_rr, 2.0)
            self.assertLess(n_rr, g_rr)
        finally:
            db.close()

    # 7. Fee-based financial NOT debt-exempt; Capital-intensive infra allowed; Gordon P/B textbook math
    def test_financial_classification_and_gordon_pb(self) -> None:
        self.assertEqual(classify_financial_type("Financial Services", "Asset Management Company", "Sample AMC"), "FEE_BASED_FIN")
        self.assertEqual(classify_financial_type("Financial Services", "Stock Exchange", "Sample Exchange"), "FEE_BASED_FIN")
        self.assertEqual(classify_financial_type("Financial Services", "Private Sector Bank", "Sample Bank"), "LENDER_BFSI")
        just_pb, g = gordon_justified_pb(roe_pct=18.0, coe_pct=12.0, max_g_pct=6.0)
        # g = min(6.3, 6.0, 10.0) = 6.0 -> (18 - 6) / (12 - 6) = 2.00
        self.assertEqual(g, 6.0)
        self.assertEqual(just_pb, 2.0)

        # Asset-light Graham omitted
        val = evaluate_valuation(
            {"cmp": 2500.0, "pe_ratio": 22.0, "industry_pe": 25.0, "pb_ratio": 10.0, "roe": 42.0, "eps": 113.0, "book_value": 250.0},
            is_lender_bfsi=False,
            is_asset_light=True,
        )
        self.assertIn("Graham omitted", val["valuation_justification"])

    # 8. Holiday coverage & historical point-in-time replay
    def test_holiday_coverage_and_point_in_time_replay(self) -> None:
        c26 = check_calendar_coverage(date(2026, 12, 7))
        self.assertEqual(c26.status, "confirmed")
        self.assertEqual(c26.next_year_status, "tentative")
        self.assertIsNotNone(c26.warning)  # Within 30d of year-end 2026!

        c27 = check_calendar_coverage(date(2027, 2, 10))
        self.assertEqual(c27.status, "tentative")

        c28 = check_calendar_coverage(date(2028, 3, 15))
        self.assertEqual(c28.status, "missing")

        replay = resolve_market_session(as_of_date="2026-11-12")
        self.assertTrue(replay.is_historical_replay)
        self.assertEqual(replay.expected_ohlcv_date, date(2026, 11, 12))

    # 9. Security: Jinja2 autoescaping prevents XSS & secret scrubber masks API keys
    def test_security_xss_escaping_and_secret_scrubbing(self) -> None:
        self.assertEqual(_scrub_secret("error key=AIzaSECRET123 failed", "AIzaSECRET123"), "error key=***REDACTED*** failed")
        self.assertEqual(sanitize_http_url("javascript:alert(1)"), "")
        self.assertEqual(sanitize_http_url("data:text/html,<script>alert(1)</script>"), "")
        self.assertEqual(sanitize_http_url("https://www.bseindia.com/filing.pdf"), "https://www.bseindia.com/filing.pdf")

        cfg = PipelineConfig()
        cfg.report_dir = self.tmpdir / "xss_rep"
        rep = ReportGenerator(cfg)
        sess = resolve_market_session(as_of_date="2026-12-07")
        regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 14.0, 0.0, 1.0, "OK")
        gate_sum = FinalAuditGate(cfg).run(
            requested_tickers=["T1"],
            failed_tickers=[],
            analytics={},
            audit_df=pd.DataFrame(),
            chart_rows=[],
            ranking_bundle={"ranking_rows": [], "horizon_rows": []},
            session_info=sess,
        )
        xss_news = pd.DataFrame([
            {
                "ticker": "T1",
                "date": "2026-12-07",
                "headline": "<script>alert('xss')</script> Earnings beat",
                "url": "javascript:alert(1)",
                "source": "test",
                "sentiment_tag": "POSITIVE",
            }
        ])
        analytics = {
            "T1": {
                "company_name": "<b>Injected</b> Co",
                "sector": "IT",
                "fin_type": "NON_FIN",
                "is_lender_bfsi": False,
                "is_capital_intensive": False,
                "is_asset_light": True,
                "is_cyclical": False,
                "surveillance_flag": "NONE",
                "fundamentals": {"cmp": 100.0},
                "technicals": {"cmp": 100.0},
            }
        }
        top_row = {
            "ticker": "T1",
            "diversified_rank": 1,
            "final_rank": 1,
            "fundamental_score": 70.0,
            "valuation_score": 65.0,
            "technical_score": 72.0,
            "raw_fundamental_score": 70.0,
            "raw_valuation_score": 65.0,
            "raw_technical_score": 72.0,
            "shrink_factor": 1.0,
            "composite_score": 69.7,
            "valuation_status": "Undervalued",
            "valuation_justification": "Good",
            "pledge_status": "VERIFIED_LOW",
            "trade_bias": "BUY",
            "event_risk_flag": None,
            "is_disqualified": False,
        }
        out = rep.generate(
            run_date="2026-12-07",
            report_stem="xss_test",
            is_demo=True,
            etl_meta={"requested_tickers": ["T1"], "failed_tickers": [], "sources_used": ["test"]},
            session_info=sess,
            regime=regime,
            analytics=analytics,
            audit_df=pd.DataFrame([{"ticker": "T1", "overall_status": "VERIFIED", "latest_price_date": "2026-12-04", "confidence_score": 100.0, "freshness_status": "FRESH"}]),
            chart_rows=[],
            ranking_bundle={"ranking_rows": [top_row], "top_master": [top_row], "disqualified": [], "intraday": [], "swing": [], "long_term": []},
            audit_summary=gate_sum,
            outcome_bundle={"summary": {"total": 0}, "rows": []},
            news_df=xss_news,
        )
        html_text = out["html"].read_text(encoding="utf-8")
        self.assertNotIn("<script>alert('xss')</script>", html_text)
        self.assertIn("&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;", html_text)
        self.assertNotIn("javascript:alert(1)", html_text)

    # 10. Phase 3.5 daily fallback disclosure
    def test_chart_analyst_discloses_daily_fallback(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [{"ticker": "FB_TEST", "company_name": "Fallback Co"}])
            rows = _make_ohlcv("2026-12-04", 75, 100.0, 0.35)
            for r in rows:
                r["ticker"] = "FB_TEST"
            db.upsert_many("ohlcv_daily", rows)

            class _EmptyYF(YFinanceClient):
                def fetch_intraday_candles(self, ticker: str, interval: str = "15m", period: str = "5d") -> pd.DataFrame:
                    return pd.DataFrame()

            cfg = PipelineConfig()
            analyst = LiveChartAnalyst(cfg.analysis, cfg.scoring, db, _EmptyYF(cfg.scraping), self.tmpdir / "charts")
            res = analyst.run(
                run_date="2026-12-07",
                analytics={
                    "FB_TEST": {
                        "company_name": "Fallback Co",
                        "prelim_score": 80.0,
                        "technical_score": 75.0,
                        "fundamentals": {"cmp": 125.0, "promoter_pledge_pct": 0.0},
                        "technicals": {"cmp": 125.0, "avg_volume_20d": 500_000.0, "trend_signal": "Strong Uptrend", "support_level": 120.0, "resistance_level": 130.0},
                    }
                },
                demo=False,
                latest_session_date="2026-12-04",
            )
            self.assertEqual(len(res), 1)
            self.assertTrue(res[0]["is_intraday_fallback"])
            self.assertEqual(res[0]["bar_interval"], "1D (Fallback)")
            self.assertEqual(res[0]["vwap_label"], "20D Typical MA")
            self.assertIn("N/A", res[0]["orb_status"])
            self.assertFalse(res[0]["applied_to_score"])  # Advisory default!
            self.assertTrue(Path(res[0]["chart_image_path"]).exists())
        finally:
            db.close()

    # 11. End-to-end --demo --strict run + ASM block + Cap-intensive infra + signal_outcomes tracker
    def test_end_to_end_demo_strict_and_outcome_tracker(self) -> None:
        out_dir = self.tmpdir / "e2e_reports"
        rc = cli_main([
            "--demo",
            "--strict",
            "--run-date", "2026-12-07",
            "--db-url", self.db_url,
            "--output-dir", str(out_dir),
            "--report-stem", "e2e_demo",
        ])
        self.assertEqual(rc, 0)
        self.assertTrue((out_dir / "e2e_demo.html").exists())
        self.assertTrue((out_dir / "e2e_demo.md").exists())

        db = DatabaseManager(self.db_url)
        try:
            # Verify ASM surveillance blocked from Intraday MIS!
            asm_intra = db.query_df(
                "SELECT * FROM horizon_rankings WHERE run_date='2026-12-07' AND horizon='INTRADAY' AND ticker='SAMPLE_ASM'"
            )
            self.assertEqual(len(asm_intra), 0, "ASM_2 stock must be blocked from Intraday MIS")

            # Verify capital-intensive infra (D/E 2.6x <= 3.5x) was NOT falsely disqualified!
            infra = db.query_df(
                "SELECT is_disqualified FROM analysis_rankings WHERE run_date='2026-12-07' AND ticker='SAMPLE_INFR1'"
            )
            if not infra.empty:
                self.assertEqual(int(infra["is_disqualified"].iloc[0]), 0)

            # Verify high-pledge stock IS disqualified & stale stock IS quarantined
            pl = db.query_df(
                "SELECT is_disqualified FROM analysis_rankings WHERE run_date='2026-12-07' AND ticker='SAMPLE_PLEDGE'"
            )
            self.assertEqual(int(pl["is_disqualified"].iloc[0]), 1)
            stale = db.query_df(
                "SELECT overall_status FROM data_quality_audit WHERE run_date='2026-12-07' AND ticker='SAMPLE_STALE'"
            )
            self.assertEqual(str(stale["overall_status"].iloc[0]), "QUARANTINED")

            # Verify forward-return tracker evaluated seeded historical signals!
            outcomes = db.fetch_table("signal_outcomes")
            self.assertGreaterEqual(len(outcomes), 1, "Forward outcome tracker should evaluate seeded historical signals")
            summary = SignalOutcomeTracker(db).summarize_outcomes()
            self.assertGreaterEqual(summary["total"], 1)
        finally:
            db.close()



    # 12. Fee-based financial high D/E is disqualified; lender BFSI & cap-intensive are properly handled
    def test_fee_based_financial_not_debt_exempt_vs_lender_bfsi(self) -> None:
        from ranker import _check_disqualifiers
        cfg = PipelineConfig().scoring
        base_tech = {"avg_volume_20d": 500_000.0, "avg_turnover_cr": 20.0}
        amc = {
            "fin_type": "FEE_BASED_FIN",
            "is_lender_bfsi": False,
            "is_capital_intensive": False,
            "fundamentals": {"debt_to_equity": 2.5, "interest_coverage": 5.0, "operating_cash_flow": 100.0, "promoter_pledge_pct": 0.0},
            "technicals": base_tech,
        }
        bank = {
            "fin_type": "LENDER_BFSI",
            "is_lender_bfsi": True,
            "is_capital_intensive": False,
            "fundamentals": {"debt_to_equity": 6.5, "interest_coverage": 1.2, "operating_cash_flow": -50.0, "promoter_pledge_pct": 0.0},
            "technicals": base_tech,
        }
        infra = {
            "fin_type": "NON_FIN",
            "is_lender_bfsi": False,
            "is_capital_intensive": True,
            "fundamentals": {"debt_to_equity": 2.6, "net_debt_to_ebitda": 4.0, "interest_coverage": 3.0, "operating_cash_flow": -10.0, "promoter_pledge_pct": 0.0},
            "technicals": base_tech,
        }
        self.assertTrue(any("fee-based fin" in r for r in _check_disqualifiers(amc, "VERIFIED_LOW", cfg)))
        self.assertEqual(_check_disqualifiers(bank, "VERIFIED_LOW", cfg), [])
        self.assertEqual(_check_disqualifiers(infra, "VERIFIED_LOW", cfg), [])

    # 13. --chart-all stays advisory by default; --experimental-chart-score opts in & reconciles Gate B
    def test_chart_all_advisory_vs_experimental_score(self) -> None:
        out_dir = self.tmpdir / "uniform_adv"
        rc1 = cli_main([
            "--demo", "--chart-all", "--strict",
            "--run-date", "2026-12-07", "--db-url", self.db_url,
            "--output-dir", str(out_dir), "--report-stem", "u_adv",
        ])
        self.assertEqual(rc1, 0)
        db = DatabaseManager(self.db_url)
        try:
            ch1 = db.query_df("SELECT applied_to_score FROM chart_analyses WHERE run_date='2026-12-07'")
            self.assertGreater(len(ch1), 10)
            self.assertTrue((ch1["applied_to_score"] == 0).all(), "--chart-all alone must remain advisory!")
        finally:
            db.close()

        rc2 = cli_main([
            "--demo", "--chart-all", "--experimental-chart-score", "--strict",
            "--run-date", "2026-12-07", "--db-url", self.db_url,
            "--output-dir", str(self.tmpdir / "uniform_exp"), "--report-stem", "u_exp",
        ])
        self.assertEqual(rc2, 0)
        db = DatabaseManager(self.db_url)
        try:
            ch2 = db.query_df("SELECT applied_to_score FROM chart_analyses WHERE run_date='2026-12-07'")
            self.assertTrue((ch2["applied_to_score"] == 1).all())
        finally:
            db.close()


    # 14. Split / bonus / dividend overlap seam detection
    def test_split_seam_detection(self) -> None:
        from etl import detect_ohlcv_adjustment_seam
        stored = pd.DataFrame([
            {"date": "2026-12-01", "close": 1000.0},
            {"date": "2026-12-02", "close": 1010.0},
            {"date": "2026-12-03", "close": 1020.0},
        ])
        clean_fresh = pd.DataFrame([
            {"date": "2026-12-02", "close": 1010.0},
            {"date": "2026-12-03", "close": 1020.0},
            {"date": "2026-12-04", "close": 1025.0},
        ])
        split_fresh = pd.DataFrame([
            {"date": "2026-12-02", "close": 505.0},  # 2:1 split retrospectively adjusted!
            {"date": "2026-12-03", "close": 510.0},
            {"date": "2026-12-04", "close": 512.5},
        ])
        div_fresh = pd.DataFrame([
            {"date": "2026-12-03", "close": 1005.0},  # ~1.5% special dividend adjustment
        ])
        self.assertFalse(detect_ohlcv_adjustment_seam(stored, clean_fresh)[0])
        has_split, diff_s = detect_ohlcv_adjustment_seam(stored, split_fresh)
        self.assertTrue(has_split)
        self.assertAlmostEqual(diff_s, 50.0, delta=0.5)
        self.assertTrue(detect_ohlcv_adjustment_seam(stored, div_fresh, tolerance_pct=0.25)[0])

    # 15. Gate B emits explicit NOT_CHECKED when exchange surveillance / ban / pledge feeds are absent
    def test_gate_b_reports_not_checked_when_feeds_absent(self) -> None:
        cfg = PipelineConfig()
        sess = resolve_market_session(as_of_date="2026-12-07")
        rank_row = {
            "ticker": "LIVE1",
            "is_disqualified": False,
            "data_confidence": 94.0,
            "field_completeness_pct": 100.0,
            "shrink_factor": 0.94,
            "raw_fundamental_score": 70.0,
            "raw_valuation_score": 65.0,
            "raw_technical_score": 72.0,
            "fundamental_score": 68.8,
            "valuation_score": 64.1,
            "technical_score": 70.68,
            "chart_adj": 0.0,
            "composite_score": round(0.45 * 68.8 + 0.20 * 64.1 + 0.35 * 70.68, 2),
            "valuation_status": "Undervalued",
        }
        analytics = {
            "LIVE1": {
                "is_lender_bfsi": False,
                "is_capital_intensive": False,
                "surveillance_flag": "NONE",
                "fundamentals": {"debt_to_equity": 0.2, "operating_cash_flow": 500.0, "promoter_pledge_pct": None},
                "technicals": {"avg_volume_20d": 500_000.0, "avg_turnover_cr": 25.0},
            }
        }
        aud_df = pd.DataFrame([{
            "ticker": "LIVE1",
            "overall_status": "VERIFIED",
            "freshness_status": "FRESH",
            "latest_price_date": "2026-12-04",
            "pledge_status": "UNKNOWN",
            "fundamental_age_days": 68,
        }])
        res = FinalAuditGate(cfg).run(
            requested_tickers=["LIVE1"],
            failed_tickers=[],
            analytics=analytics,
            audit_df=aud_df,
            chart_rows=[],
            ranking_bundle={"ranking_rows": [rank_row], "horizon_rows": []},
            session_info=sess,
            data_coverage={"surveillance_loaded": False, "fno_ban_loaded": False, "events_loaded": False},
        )
        ck6 = next(c for c in res.checks if c.check_id == 6)
        self.assertEqual(ck6.status, "NOT_CHECKED")
        self.assertIn("ASM/GSM/T2T", ck6.detail)
        self.assertIn("F&O ban", ck6.detail)
        self.assertIn("promoter pledge", ck6.detail)
        self.assertEqual(res.not_checked_count, 1)
        self.assertEqual(res.warn_count, 0)
        self.assertEqual(res.overall_status, "REVIEW_REQUIRED", "NOT_CHECKED must escalate to REVIEW_REQUIRED!")

    # 16. Standalone Gate B reference formula catches tampered composite / net R:R
    def test_gate_b_catches_tampered_math(self) -> None:
        cfg = PipelineConfig()
        sess = resolve_market_session(as_of_date="2026-12-07")
        tampered = {
            "ticker": "BAD1",
            "is_disqualified": False,
            "data_confidence": 100.0,
            "field_completeness_pct": 100.0,
            "shrink_factor": 1.0,
            "raw_fundamental_score": 60.0,
            "raw_valuation_score": 60.0,
            "raw_technical_score": 60.0,
            "fundamental_score": 60.0,
            "valuation_score": 60.0,
            "technical_score": 60.0,
            "chart_adj": 0.0,
            "composite_score": 99.0,  # Tampered!
            "valuation_status": "Fairly Valued",
        }
        res = FinalAuditGate(cfg).run(
            requested_tickers=["BAD1"],
            failed_tickers=[],
            analytics={"BAD1": {"fundamentals": {}, "technicals": {}, "surveillance_flag": "NONE"}},
            audit_df=pd.DataFrame([{"ticker": "BAD1", "overall_status": "VERIFIED", "freshness_status": "FRESH", "pledge_status": "VERIFIED_LOW"}]),
            chart_rows=[],
            ranking_bundle={"ranking_rows": [tampered], "horizon_rows": []},
            session_info=sess,
        )
        self.assertEqual(res.overall_status, "FAILED_AUDIT")
        self.assertEqual(next(c for c in res.checks if c.check_id == 4).status, "FAIL")

    # 17. Tracker: Intraday 1-bar expiry, pre-market off-by-one fix, net-of-cost & gap-through stop fill
    def test_tracker_intraday_1bar_premarket_gap_fill_and_costs(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [
                {"ticker": "INTRA_T", "company_name": "Intra Test"},
                {"ticker": "GAP_T", "company_name": "Gap Test"},
            ])
            # Pre-market signal on 2026-12-02 should evaluate ON 2026-12-02 (1 bar only!)
            db.upsert_many("ohlcv_daily", [
                {"ticker": "INTRA_T", "date": "2026-12-01", "open": 99, "high": 101, "low": 98, "close": 100, "volume": 100000},
                {"ticker": "INTRA_T", "date": "2026-12-02", "open": 100, "high": 101.5, "low": 99.5, "close": 101.0, "volume": 100000},
                {"ticker": "INTRA_T", "date": "2026-12-03", "open": 101, "high": 120, "low": 100, "close": 119.0, "volume": 100000},
                # Swing BUY enters Day 1 cleanly at open=100, then gaps overnight Day 2 at open=92 below SL=98!
                {"ticker": "GAP_T", "date": "2026-12-01", "open": 99, "high": 101, "low": 98, "close": 100, "volume": 100000},
                {"ticker": "GAP_T", "date": "2026-12-02", "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 120000},
                {"ticker": "GAP_T", "date": "2026-12-03", "open": 92.0, "high": 95.0, "low": 91.0, "close": 94.0, "volume": 200000},
            ])
            db.upsert_many("horizon_rankings", [
                {
                    "run_date": "2026-12-02", "horizon": "INTRADAY", "ticker": "INTRA_T",
                    "score": 75.0, "rank": 1, "signal": "BUY_BIAS", "list_bucket": "TOP_BUY",
                    "session_timing": "PRE_MARKET",
                    "entry_ref": 100.0, "stop_loss_ref": 98.0, "target_ref": 105.0, "est_cost_pct": 0.10,
                },
                {
                    "run_date": "2026-12-01", "horizon": "SWING", "ticker": "GAP_T",
                    "score": 72.0, "rank": 1, "signal": "BUY_BIAS", "list_bucket": "TOP_BUY",
                    "session_timing": "POST_CLOSE",
                    "entry_ref": 100.0, "stop_loss_ref": 98.0, "target_ref": 106.0, "est_cost_pct": 0.30,
                },
            ])
            tr = SignalOutcomeTracker(db, min_sample_size=30)
            res = tr.evaluate_all(as_of_date="2026-12-04")
            by_t = {r["ticker"]: r for r in res["rows"]}

            # INTRA_T expired after 1 bar on 2026-12-02 (+1.0% gross - 0.10% cost = +0.90% net!), did NOT grab day-2 +19%!
            self.assertEqual(by_t["INTRA_T"]["days_to_outcome"], 1)
            self.assertEqual(by_t["INTRA_T"]["barrier_outcome"], "EXPIRED_PROFIT")
            self.assertAlmostEqual(by_t["INTRA_T"]["ret_1d_pct"], 0.90, places=2)
            self.assertIsNone(by_t["INTRA_T"]["ret_5d_pct"])
            self.assertIsNone(by_t["INTRA_T"]["ret_20d_pct"])

            # GAP_T gapped open at 92 vs SL 98 -> loss = 8.0 + 0.30 = 8.30 on planned risk 2.30 -> -3.61R!
            self.assertEqual(by_t["GAP_T"]["barrier_outcome"], "STOP_HIT")
            self.assertLess(by_t["GAP_T"]["realized_r_mult"], -3.0)
            self.assertIn("92.00", str(by_t["GAP_T"]["gap_fill_note"]))

            # Sample-size warning active since n=2 < 30!
            self.assertIsNotNone(res["summary"]["sample_size_warning"])
        finally:
            db.close()

    # 18. Back-dated --run-date live replay blocked when zero dated fundamentals exist (exit 4)
    def test_replay_lookahead_guard_blocks_without_override(self) -> None:
        rc = cli_main([
            "--run-date", "2026-09-15",
            "--db-url", self.db_url,
            "--output-dir", str(self.tmpdir / "rep_block"),
        ])
        self.assertEqual(rc, 4, "Live historical replay with 0 dated snapshots must exit 4 by default")

    # 19. Screener HTML fixture parser: strict FCF (no investing CF fallback!), annual vs TTM Net Debt/EBITDA, bank NPA, layout alarm
    def test_screener_html_fixture_parsing_and_layout_alarm(self) -> None:
        from scrapers.http_client import PoliteHttpClient
        from scrapers.screener import ScreenerScraper

        sample_html = """
        <html><body>
        <h1>Fixture Corp Ltd</h1>
        <a href="https://www.bseindia.com/stock-share-price/x/y/500999/">BSE: 500999</a>
        <ul id="top-ratios">
          <li><span class="name">Market Cap</span><span class="value">₹ 50,000 Cr.</span></li>
          <li><span class="name">Current Price</span><span class="value">₹ 500</span></li>
          <li><span class="name">Stock P/E</span><span class="value">20.0</span></li>
          <li><span class="name">Book Value</span><span class="value">₹ 100</span></li>
          <li><span class="name">Dividend Yield</span><span class="value">1.5 %</span></li>
          <li><span class="name">ROCE</span><span class="value">24.0 %</span></li>
          <li><span class="name">ROE</span><span class="value">22.0 %</span></li>
        </ul>
        <section id="peers"><p class="sub"><a>Capital Goods</a><a>Electrical Equipment</a></p></section>
        <section id="profit-loss"><table class="data-table">
          <tr><th></th><th>Mar 2024</th><th>Mar 2025</th><th>Mar 2026</th><th>TTM</th></tr>
          <tr><td>Sales +</td><td>8000</td><td>9000</td><td>10000</td><td>12000</td></tr>
          <tr><td>Operating Profit</td><td>1600</td><td>1800</td><td>2000</td><td>4000</td></tr>
          <tr><td>OPM %</td><td>20%</td><td>20%</td><td>20%</td><td>33%</td></tr>
          <tr><td>Interest</td><td>100</td><td>100</td><td>100</td><td>100</td></tr>
          <tr><td>Depreciation</td><td>200</td><td>200</td><td>200</td><td>200</td></tr>
          <tr><td>Net Profit +</td><td>900</td><td>1000</td><td>1200</td><td>2400</td></tr>
          <tr><td>EPS in Rs</td><td>18</td><td>20</td><td>25</td><td>30</td></tr>
        </table></section>
        <section id="balance-sheet"><table class="data-table">
          <tr><th></th><th>Mar 2025</th><th>Mar 2026</th></tr>
          <tr><td>Equity Capital</td><td>100</td><td>100</td></tr>
          <tr><td>Reserves</td><td>4900</td><td>4900</td></tr>
          <tr><td>Borrowings +</td><td>2000</td><td>2500</td></tr>
          <tr><td>Cash Equivalents</td><td>400</td><td>500</td></tr>
        </table></section>
        <section id="cash-flow"><table class="data-table">
          <tr><th></th><th>Mar 2025</th><th>Mar 2026</th></tr>
          <tr><td>Cash from Operating Activity +</td><td>1500</td><td>1800</td></tr>
          <tr><td>Cash from Investing Activity +</td><td>-3000</td><td>-4500</td></tr>
        </table></section>
        <section id="quarters"><table class="data-table">
          <tr><th></th><th>Jun 2026</th><th>Sep 2026</th></tr>
          <tr><td>Sales +</td><td>2800</td><td>3000</td></tr>
          <tr><td>Gross NPA %</td><td>1.4%</td><td>1.2%</td></tr>
          <tr><td>Net NPA %</td><td>0.4%</td><td>0.3%</td></tr>
        </table></section>
        <section id="shareholding"><table class="data-table">
          <tr><th></th><th>Jun 2026</th><th>Sep 2026</th></tr>
          <tr><td>Promoters +</td><td>52.0%</td><td>52.0%</td></tr>
          <tr><td>Pledged %</td><td>2.5%</td><td>1.5%</td></tr>
          <tr><td>FIIs +</td><td>20.0%</td><td>21.0%</td></tr>
          <tr><td>Public +</td><td>28.0%</td><td>27.0%</td></tr>
        </table></section>
        </body></html>
        """
        cfg = PipelineConfig()
        http = PoliteHttpClient(cfg.scraping, self.tmpdir / "cache")
        scr = ScreenerScraper(http)
        parsed = scr.parse_company_html("FIXT", sample_html)
        self.assertIsNotNone(parsed)
        f = parsed["fundamentals"]
        # FCF must be None because ONLY total Cash from Investing Activity exists (no Fixed Assets Purchased!)
        self.assertIsNone(f["free_cash_flow"])
        self.assertEqual(f["operating_cash_flow"], 1800.0)
        # Net Debt = 2500 - 500 = 2000; must divide by ANNUAL Mar 2026 Op Profit (2000 -> 1.0x), NOT TTM (4000 -> 0.5x)!
        self.assertAlmostEqual(f["net_debt_to_ebitda"], 1.0, places=2)
        self.assertEqual(f["latest_quarter_date"], "2026-09-30")
        self.assertEqual(f["gnpa_pct"], 1.2)
        self.assertEqual(f["nnpa_pct"], 0.3)
        self.assertEqual(f["promoter_pledge_pct"], 1.5)
        self.assertIsNone(f["nim_pct"])

        # Layout-change alarm triggers after 3 consecutive HTML 200 pages lacking id="top-ratios"
        class _BrokenHTTP(PoliteHttpClient):
            def get_text(self, url: str, **kwargs):
                return "<html><body>" + ("x" * 2000) + "</body></html>"

        scr_bad = ScreenerScraper(_BrokenHTTP(cfg.scraping, self.tmpdir / "cache2"))
        scr_bad.fetch_company("AAA")
        scr_bad.fetch_company("BBB")
        self.assertGreaterEqual(len(scr_bad.layout_warnings), 1)

    # 20. Word-boundary sector classification prevents substring misclassifications
    def test_word_boundary_sector_keywords(self) -> None:
        from scrapers.normalize import is_capital_intensive_sector, is_cyclical_sector
        self.assertEqual(classify_financial_type("Media & Entertainment", "Broadcasting", "Zee Entertainment"), "NON_FIN")
        self.assertFalse(is_capital_intensive_sector("Textiles", "Apparel Exports"))
        self.assertFalse(is_capital_intensive_sector("Logistics", "Road Transport"))
        self.assertFalse(is_cyclical_sector("FMCG", "Soaps & Toiletries"))
        self.assertTrue(is_capital_intensive_sector("Infrastructure", "Ports & Shipping"))
        self.assertEqual(classify_financial_type("Financial Services", "RTA & Registry", "CAMS"), "FEE_BASED_FIN")

    # 21. Textbook two-stage Residual Income P/B invariants (fixes ad-hoc H-model bug!)
    def test_residual_income_pb_economic_invariants(self) -> None:
        from analyzer import residual_income_justified_pb, reverse_dcf_implied_growth
        # ROE == CoE MUST equal 1.00 regardless of growth rate!
        self.assertEqual(residual_income_justified_pb(12.0, 12.0, near_term_g_pct=5.0)[0], 1.0)
        self.assertEqual(residual_income_justified_pb(12.0, 12.0, near_term_g_pct=15.0)[0], 1.0)
        # ROE < CoE MUST be < 1.00, AND faster growth destroys MORE value!
        pb_low_slow = residual_income_justified_pb(8.0, 12.0, near_term_g_pct=5.0)[0]
        pb_low_fast = residual_income_justified_pb(8.0, 12.0, near_term_g_pct=15.0)[0]
        self.assertLess(pb_low_slow, 1.0)
        self.assertLess(pb_low_fast, pb_low_slow)
        # ROE = 25%, g = 15%, CoE = 12% must sit in sane 2-stage range (NOT 8.3x!)
        pb_25 = residual_income_justified_pb(25.0, 12.0, near_term_g_pct=15.0)[0]
        self.assertTrue(2.0 <= pb_25 <= 4.0, f"Expected sane 2-stage P/B for 25% ROE, got {pb_25}")
        self.assertIsNotNone(reverse_dcf_implied_growth(pb=4.0, roe_pct=24.0, coe_pct=12.0))

    # 22. Walk-forward baseline backtester & atomic SQLite backup
    def test_walk_forward_backtest_and_sqlite_backup(self) -> None:
        from backtest import run_walk_forward_baseline
        db = DatabaseManager(self.db_url)
        try:
            full = generate_demo_bundle(run_date="2026-12-07", anchor_session_date="2026-12-04")
            db.upsert_many("companies", full["companies"])
            db.upsert_many("ohlcv_daily", full["ohlcv_rows"])
            bt = run_walk_forward_baseline(db, top_k=4, hold_bars=20, step_bars=20, warmup_bars=200)
            self.assertGreaterEqual(bt["periods"], 1)
            self.assertIn("technical-only", bt["warning"].lower())
            bak = db.backup_sqlite(self.tmpdir / "backup" / "eq_bak.db")
            self.assertTrue(bak.exists() and bak.stat().st_size > 10_000)
        finally:
            db.close()


    # 23. Exact reproduction of 1:2 split + 5% rally in tracker (MUST NOT report -49.5% / STOP_HIT!)
    def test_tracker_handles_post_signal_split_without_false_stop(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [{"ticker": "SPLIT_CO", "company_name": "Split Co"}])
            # Stored signal was on PRE-SPLIT basis: entry=1000, SL=960, Target=1080
            db.upsert_many("horizon_rankings", [{
                "run_date": "2026-11-02", "horizon": "SWING", "ticker": "SPLIT_CO",
                "score": 78.0, "rank": 1, "signal": "BUY_BIAS", "list_bucket": "TOP_BUY",
                "session_timing": "POST_CLOSE",
                "entry_ref": 1000.0, "stop_loss_ref": 960.0, "target_ref": 1080.0, "est_cost_pct": 0.30,
            }])
            # Later 1:2 split halves adjusted OHLCV: anchor bar is now 500, next bar rallies +5% to 525!
            db.upsert_many("ohlcv_daily", [
                {"ticker": "SPLIT_CO", "date": "2026-11-02", "open": 498, "high": 502, "low": 496, "close": 500.0, "volume": 200000},
                {"ticker": "SPLIT_CO", "date": "2026-11-03", "open": 500.0, "high": 527.0, "low": 499.0, "close": 525.0, "volume": 250000},
            ])
            res = SignalOutcomeTracker(db).evaluate_all(as_of_date="2026-11-04")
            row = res["rows"][0]
            self.assertAlmostEqual(row["split_adj_factor"], 0.5, places=4)
            self.assertNotEqual(row["barrier_outcome"], "STOP_HIT")
            self.assertAlmostEqual(row["ret_1d_pct"], 4.70, places=2)  # +5.0% gross - 0.30% cost!
        finally:
            db.close()

    # 24. Day-0 entry gap past SL is recorded SKIPPED_GAP_OPEN (no uncapturable phantom loss)
    def test_tracker_skips_day0_gap_invalidated_open(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [{"ticker": "DAY0_GAP", "company_name": "Day0 Gap Co"}])
            db.upsert_many("horizon_rankings", [{
                "run_date": "2026-12-01", "horizon": "SWING", "ticker": "DAY0_GAP",
                "score": 74.0, "rank": 1, "signal": "BUY_BIAS", "list_bucket": "TOP_BUY",
                "session_timing": "POST_CLOSE",
                "entry_ref": 100.0, "stop_loss_ref": 97.0, "target_ref": 106.0, "est_cost_pct": 0.30,
            }])
            db.upsert_many("ohlcv_daily", [
                {"ticker": "DAY0_GAP", "date": "2026-12-01", "open": 99, "high": 101, "low": 98, "close": 100.0, "volume": 100000},
                {"ticker": "DAY0_GAP", "date": "2026-12-02", "open": 94.0, "high": 96.0, "low": 93.0, "close": 95.0, "volume": 200000},
            ])
            res = SignalOutcomeTracker(db).evaluate_all(as_of_date="2026-12-04")
            self.assertEqual(res["rows"][0]["barrier_outcome"], "SKIPPED_GAP_OPEN")
            self.assertIsNone(res["rows"][0]["realized_r_mult"])
            self.assertEqual(res["summary"]["skipped_gap"], 1)
        finally:
            db.close()

    # 25. Historical replay is strictly READ-ONLY (never overwrites a genuine past snapshot)
    def test_replay_is_readonly_and_never_overwrites_historical_snapshot(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [{"ticker": "SNAP1", "company_name": "Snapshot Co", "sector": "IT"}])
            db.upsert_many("fundamentals", [
                {
                    "ticker": "SNAP1", "fetch_date": "2026-09-15", "latest_quarter_date": "2026-06-30",
                    "cmp": 200.0, "pe_ratio": 12.5, "pb_ratio": 2.0, "roe": 20.0, "roce": 22.0,
                    "debt_to_equity": 0.1, "revenue_cagr_3y": 12.0, "profit_cagr_3y": 14.0,
                    "opm_pct": 20.0, "operating_cash_flow": 400.0, "promoter_holding_pct": 55.0,
                    "promoter_pledge_pct": 0.0, "source": "historical_archive",
                },
                {
                    "ticker": "SNAP1", "fetch_date": "2026-12-07", "latest_quarter_date": "2026-09-30",
                    "cmp": 320.0, "pe_ratio": 30.0, "pb_ratio": 3.5, "roe": 21.0, "roce": 23.0,
                    "debt_to_equity": 0.1, "revenue_cagr_3y": 12.0, "profit_cagr_3y": 14.0,
                    "opm_pct": 20.0, "operating_cash_flow": 420.0, "promoter_holding_pct": 55.0,
                    "promoter_pledge_pct": 0.0, "source": "live_today",
                },
            ])
            rows = _make_ohlcv("2026-12-04", 120, 150.0, 1.0)
            for r in rows:
                r["ticker"] = "SNAP1"
            db.upsert_many("ohlcv_daily", rows)
        finally:
            db.close()

        rc = cli_main([
            "--run-date", "2026-09-15",
            "--db-url", self.db_url,
            "--output-dir", str(self.tmpdir / "rep_ro"),
            "--report-stem", "ro_test",
        ])
        self.assertEqual(rc, 0)
        db = DatabaseManager(self.db_url)
        try:
            check = db.query_df("SELECT pe_ratio, source FROM fundamentals WHERE ticker='SNAP1' AND fetch_date='2026-09-15'")
            self.assertEqual(float(check["pe_ratio"].iloc[0]), 12.5)
            self.assertEqual(str(check["source"].iloc[0]), "historical_archive")
        finally:
            db.close()

    # 26. Seam replacement refuses to delete OHLCV if replacement batch is empty + holding/fintech NOT debt-exempt
    def test_atomic_replace_guard_and_holding_fintech_classification(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [{"ticker": "KEEP1", "company_name": "Keep Co"}])
            rows = _make_ohlcv("2026-12-04", 10, 100.0, 1.0)
            for r in rows:
                r["ticker"] = "KEEP1"
            db.upsert_many("ohlcv_daily", rows)
            # Empty replacement MUST leave existing 10 bars completely intact!
            self.assertEqual(db.replace_ohlcv_for_ticker("KEEP1", []), 0)
            self.assertEqual(len(db.fetch_ohlcv("KEEP1")), 10)
        finally:
            db.close()

        # Holding companies, fintechs, and generic "Financial Services" must NOT default to LENDER_BFSI!
        self.assertEqual(classify_financial_type("Financial Services", "Holding Company", "Bajaj Holdings"), "FEE_BASED_FIN")
        self.assertEqual(classify_financial_type("Financial Services", "Fintech", "One97 Digital"), "FEE_BASED_FIN")
        self.assertEqual(classify_financial_type("Financial Services", "Other", "Generic Fin"), "NON_FIN")
        self.assertEqual(classify_financial_type("Financial Services", "NBFC", "Bajaj Finance"), "LENDER_BFSI")
        self.assertEqual(classify_financial_type("Financial Services", "Life Insurance", "HDFC Life"), "LENDER_BFSI")

    # 27. Markdown report includes Pre-Market STALE banner + backtest simulates real Swing BUY rules
    def test_markdown_premarket_banner_and_rule_backtest(self) -> None:
        cfg = PipelineConfig()
        cfg.report_dir = self.tmpdir / "md_check"
        rep = ReportGenerator(cfg)
        sess = resolve_market_session(as_of_date="2026-12-07")
        regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 14.0, 0.0, 1.0, "OK")
        gs = FinalAuditGate(cfg).run(
            requested_tickers=["X"], failed_tickers=["FAIL_Y"], analytics={}, audit_df=pd.DataFrame(),
            chart_rows=[], ranking_bundle={"ranking_rows": [], "horizon_rows": []}, session_info=sess,
        )
        out = rep.generate(
            run_date="2026-12-07", report_stem="md_pre", is_demo=False,
            etl_meta={"requested_tickers": ["X", "FAIL_Y"], "failed_tickers": ["FAIL_Y"], "sources_used": ["t"]},
            session_info=sess, regime=regime, analytics={}, audit_df=pd.DataFrame(),
            chart_rows=[], ranking_bundle={"ranking_rows": [], "top_master": [], "disqualified": [], "intraday": [], "swing": [], "long_term": []},
            audit_summary=gs, outcome_bundle={"summary": {"total": 0}, "rows": []}, news_df=pd.DataFrame(),
            session_timing="PRE_MARKET", replay_lookahead_warning=True,
        )
        md = out["markdown"].read_text(encoding="utf-8")
        self.assertIn("STALE AFTER 09:15 IST OPEN", md)
        self.assertIn("FAIL_Y", md)
        self.assertIn("LOOK-AHEAD WARNING", md)

        from backtest import run_walk_forward_baseline
        db = DatabaseManager(self.db_url)
        try:
            full = generate_demo_bundle(run_date="2026-12-07", anchor_session_date="2026-12-04")
            db.upsert_many("companies", full["companies"])
            db.upsert_many("ohlcv_daily", full["ohlcv_rows"])
            bt = run_walk_forward_baseline(db, top_k=4, hold_bars=20, step_bars=20, warmup_bars=200)
            self.assertEqual(bt["entry_basis"], "next_bar_open")
            self.assertIn("swing_buy_rule_sim", bt)
            self.assertIn("SURVIVORSHIP BIAS", bt["warning"])
        finally:
            db.close()


    # 28. Strict SMA 200 min_periods=200 enforced in both analyzer & backtest
    def test_strict_sma200_min_periods_200(self) -> None:
        from backtest import _snapshot_metrics
        db = DatabaseManager(self.db_url)
        try:
            eng = EquityAnalysisEngine(PipelineConfig().analysis, db)
            df_199 = pd.DataFrame(_make_ohlcv("2026-12-04", 199, 100.0, 0.2))
            df_200 = pd.DataFrame(_make_ohlcv("2026-12-04", 200, 100.0, 0.2))
            self.assertIsNone(_snapshot_metrics(df_199), "backtest must reject <200 bars for SMA 200")
            snap_ok = _snapshot_metrics(df_200)
            self.assertIsNotNone(snap_ok)
            self.assertGreater(snap_ok["sma200"], 0)

            t199 = eng._compute_ticker_technicals("S199", "2026-12-07", df_199, pd.Series(dtype=float))
            t200 = eng._compute_ticker_technicals("S200", "2026-12-07", df_200, pd.Series(dtype=float))
            self.assertIsNone(t199["sma_200"])
            self.assertEqual(t199["trend_signal"], "Insufficient History")
            self.assertIsNotNone(t200["sma_200"])
        finally:
            db.close()

    # 29. Zero independent date.today() calls remain in production modules
    def test_no_raw_date_today_in_production_modules(self) -> None:
        root = Path(__file__).resolve().parent.parent
        offenders = []
        for py in list(root.glob("*.py")) + list((root / "scrapers").glob("*.py")):
            src = py.read_text(encoding="utf-8")
            if "date.today()" in src:
                offenders.append(py.name)
        self.assertEqual(offenders, [], f"Found raw date.today() in: {offenders}")

    # 30. Itemized Indian statutory transaction cost model
    def test_indian_cost_breakdown(self) -> None:
        from costs import compute_indian_roundtrip_cost
        intra = compute_indian_roundtrip_cost("INTRADAY")
        swing = compute_indian_roundtrip_cost("SWING")
        self.assertGreater(swing.stt_pct, intra.stt_pct)
        self.assertGreater(swing.total_roundtrip_pct, intra.total_roundtrip_pct)
        self.assertAlmostEqual(
            intra.brokerage_pct + intra.stt_pct + intra.exchange_tx_pct + intra.sebi_fee_pct
            + intra.stamp_duty_pct + intra.gst_pct + intra.slippage_pct,
            intra.total_roundtrip_pct,
            places=3,
        )

    # 31. Advanced backtest metrics: CAGR, MDD, Sharpe, Sortino, IC, quartiles, walk-forward OOS
    def test_advanced_backtest_metrics_and_score_validation(self) -> None:
        from backtest import compute_portfolio_metrics, run_walk_forward_baseline
        rets = np.array([2.5, -1.2, 3.1, 0.8, -2.0, 4.0, 1.5, -0.5])
        bench = np.array([1.2, -0.8, 1.5, 0.4, -1.5, 2.0, 0.9, -0.2])
        m = compute_portfolio_metrics(rets, periods_per_year=12.6, risk_free_rate_pct=6.8, benchmark_returns_pct=bench)
        for k in ("cagr_pct", "max_drawdown_pct", "sharpe_ratio", "sortino_ratio", "tracking_error_pct", "information_ratio"):
            self.assertIsNotNone(m[k], f"Missing metric {k}")
        self.assertLessEqual(m["max_drawdown_pct"], 0.0)

        db = DatabaseManager(self.db_url)
        try:
            full = generate_demo_bundle(run_date="2026-12-07", anchor_session_date="2026-12-04")
            db.upsert_many("companies", full["companies"])
            db.upsert_many("ohlcv_daily", full["ohlcv_rows"])
            bt = run_walk_forward_baseline(db, top_k=4, hold_bars=20, step_bars=20, benchmark_df=full["benchmark_df"])
            self.assertEqual(bt["sma200_min_periods"], 200)
            self.assertGreaterEqual(bt["periods"], 5)
            self.assertIn("cagr_pct", bt["advanced_metrics"])
            self.assertIn("sortino_ratio", bt["advanced_metrics"])
            self.assertIn("nifty50", bt["extra_benchmarks"])
            self.assertIn("spearman_rank_ic", bt["score_validation"])
            self.assertGreaterEqual(len(bt["score_validation"]["quartiles"]), 4)
            self.assertGreaterEqual(bt["walk_forward_oos"]["oos_periods"], 1)
        finally:
            db.close()

    # 32. Point-in-time historical constituent CSV removes survivorship bias
    def test_pit_constituents_csv_filtering(self) -> None:
        from backtest import _eligible_pit_symbols, load_pit_constituents_csv
        csv_p = self.tmpdir / "pit.csv"
        csv_p.write_text(
            "symbol,effective_date,end_date\n"
            "OLD_DELISTED,2020-01-01,2025-06-30\n"
            "NEW_ADD,2025-07-01,\n"
            "ALWAYS_IN,2020-01-01,\n",
            encoding="utf-8",
        )
        rows = load_pit_constituents_csv(csv_p)
        self.assertEqual(_eligible_pit_symbols(rows, "2025-03-15"), {"OLD_DELISTED", "ALWAYS_IN"})
        self.assertEqual(_eligible_pit_symbols(rows, "2026-01-10"), {"NEW_ADD", "ALWAYS_IN"})

    # 33. Hardened webhook: raise_for_status(), retries, non-fatal & JSONL audit trail
    def test_webhook_retries_raise_for_status_and_audit_log(self) -> None:
        import json as _json
        from unittest.mock import MagicMock, patch
        import requests as _req
        from main import _send_webhook_alert

        audit_f = self.tmpdir / "wh_audit.jsonl"
        fake_resp = MagicMock()
        fake_resp.status_code = 500
        fake_resp.raise_for_status.side_effect = _req.HTTPError("500 Server Error")
        with patch("main.requests.post", return_value=fake_resp) as m_post, patch("main.time.sleep"):
            ok = _send_webhook_alert("https://hooks.example.test/x", "TEST_FAIL", "boom", audit_log_path=audit_f, max_retries=3)
        self.assertFalse(ok)
        self.assertEqual(m_post.call_count, 3)
        rec = _json.loads(audit_f.read_text(encoding="utf-8").strip().splitlines()[-1])
        self.assertFalse(rec["success"])
        self.assertEqual(rec["status_code"], 500)

    # 34. Low-confidence / incomplete data blocked from BUY + sector_rank + model_runs logged
    def test_incomplete_data_blocked_from_buy_and_model_runs_logged(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [{"ticker": "LOWCONF", "company_name": "Low Conf Co", "sector": "IT"}])
            analytics = {
                "LOWCONF": {
                    "company_name": "Low Conf Co", "sector": "IT", "industry": "Software",
                    "fin_type": "NON_FIN", "is_lender_bfsi": False, "is_capital_intensive": False,
                    "is_asset_light": True, "is_cyclical": False, "is_fno_eligible": True,
                    "in_fno_ban": False, "surveillance_flag": "NONE",
                    "fundamentals": {"cmp": 500.0, "debt_to_equity": 0.0, "operating_cash_flow": 100.0, "promoter_pledge_pct": 0.0},
                    "technicals": {
                        "cmp": 500.0, "prev_day_high": 495.0, "prev_day_low": 485.0, "gap_pct": 0.4,
                        "intraday_range_14d_pct": 2.4, "ema_20": 480.0, "sma_50": 460.0, "sma_200": 420.0,
                        "rsi_14": 62.0, "macd_hist": 2.0, "atr_14": 12.0, "avg_volume_20d": 500_000.0,
                        "avg_turnover_cr": 25.0, "volume_ratio": 1.6, "support_level": 480.0,
                        "resistance_level": 502.0, "trend_signal": "Strong Uptrend",
                    },
                    "fundamental_score": 98.0, "technical_score": 98.0,
                    "valuation": {"valuation_score": 95.0, "valuation_status": "Undervalued", "valuation_justification": "x", "earnings_yield_pct": 6.0, "graham_number": 400.0},
                }
            }
            aud = pd.DataFrame([{"ticker": "LOWCONF", "confidence_score": 60.0, "field_completeness_pct": 55.0, "pledge_status": "VERIFIED_LOW"}])
            regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 13.0, 0.0, 1.0, "Bull")
            out = RankingEngine(PipelineConfig().scoring, db).run(
                run_date="2026-12-07", analytics=analytics, audit_df=aud, chart_rows=[], regime=regime
            )
            self.assertEqual(out["ranking_rows"][0]["trade_bias"], "HOLD")
            self.assertEqual(len(out["intraday_buy"]), 0)
            self.assertEqual(len(out["swing_buy"]), 0)
            self.assertEqual(out["ranking_rows"][0]["sector_rank"], 1)
            self.assertEqual(out["ranking_rows"][0]["sector_peer_count"], 1)
        finally:
            db.close()

        # Verify end-to-end writes model_runs row
        rc = cli_main([
            "--demo", "--strict", "--run-date", "2026-12-07",
            "--db-url", self.db_url, "--output-dir", str(self.tmpdir / "mr_rep"),
        ])
        self.assertEqual(rc, 0)
        db = DatabaseManager(self.db_url)
        try:
            mr = db.fetch_table("model_runs")
            self.assertGreaterEqual(len(mr), 1)
            self.assertEqual(str(mr["model_version"].iloc[-1]), "marc5-v4.0")
        finally:
            db.close()

    # 35. PortfolioRiskEngine enforces stock & sector caps, VaR/CVaR, stress tests & rebalancing
    def test_portfolio_risk_engine_caps_var_cvar_and_rebalance(self) -> None:
        from portfolio import PortfolioRiskEngine
        db = DatabaseManager(self.db_url)
        try:
            full = generate_demo_bundle(run_date="2026-12-07", anchor_session_date="2026-12-04")
            db.upsert_many("companies", full["companies"])
            db.upsert_many("ohlcv_daily", full["ohlcv_rows"])
            top_m = []
            analytics = {}
            for c in full["companies"][:10]:
                t = c["ticker"]
                top_m.append({"ticker": t, "is_disqualified": False})
                analytics[t] = {
                    "sector": c["sector"],
                    "fundamentals": {"cmp": 500.0},
                    "technicals": {"cmp": 500.0, "atr_14": 10.0, "atr_pct": 2.0},
                }
            eng = PortfolioRiskEngine(db, capital_inr=1_000_000.0, max_stock_weight=0.15, max_sector_weight=0.30)
            res = eng.build_portfolio(
                top_master=top_m, analytics=analytics, benchmark_df=full["benchmark_df"],
                current_holdings={top_m[0]["ticker"]: 0.40, "OLD_HOLD": 0.20},
            )
            for pos in res["positions"]:
                self.assertLessEqual(pos["weight_pct"], 15.01)
                self.assertIsNotNone(pos["trailing_stop_chandelier"])
            for sec_wt in res["sector_allocation_pct"].values():
                self.assertLessEqual(sec_wt, 30.05)
            rsk = res["risk"]
            self.assertGreaterEqual(rsk["cvar_95_1d_pct"], rsk["var_95_1d_pct"] - 0.01)
            self.assertLessEqual(rsk["historical_mdd_pct"], 0.0)
            acts = {x["ticker"]: x["action"] for x in res["rebalance"]}
            self.assertEqual(acts[top_m[0]["ticker"]], "TRIM")
            self.assertEqual(acts["OLD_HOLD"], "EXIT")
        finally:
            db.close()



class TestInstitutionalQuantV3(unittest.TestCase):
    """Verify Marc 5 v3.0 Aladdin/Barra factor math & daily HFT microstructure proxies."""

    def test_winsorized_zscore_and_cdf(self) -> None:
        from quant_models import winsorized_zscore, zscore_to_cdf_score, grinold_kahn_expected_alpha

        s = pd.Series([10.0, 12.0, 11.0, 13.0, 12.5, 500.0])  # Extreme outlier
        z = winsorized_zscore(s, clip_sigma=3.0)
        self.assertLessEqual(float(z.max()), 3.0)
        self.assertGreaterEqual(float(z.min()), -3.0)
        self.assertAlmostEqual(zscore_to_cdf_score(0.0), 50.0, places=2)
        self.assertGreater(zscore_to_cdf_score(1.5), zscore_to_cdf_score(0.0))
        # Grinold-Kahn Fundamental Law: E[alpha] = IC * sigma * z
        alpha = grinold_kahn_expected_alpha(2.0, 30.0, ic=0.05)
        self.assertAlmostEqual(alpha, 3.0, places=2)

    def test_ledoit_wolf_and_mctr_identity(self) -> None:
        from quant_models import ledoit_wolf_covariance, portfolio_risk_decomposition

        rng = np.random.default_rng(42)
        rets = rng.normal(0.0005, 0.015, size=(120, 5))
        cov, delta = ledoit_wolf_covariance(rets)
        self.assertEqual(cov.shape, (5, 5))
        self.assertTrue(0.0 <= delta <= 1.0)
        eigvals = np.linalg.eigvalsh(cov)
        self.assertTrue(np.all(eigvals >= -1e-10))

        w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        pvol, mctr, pcr = portfolio_risk_decomposition(w, cov * 252.0)
        self.assertGreater(pvol, 0.0)
        self.assertAlmostEqual(float(np.sum(w * mctr)), pvol, places=6)
        self.assertAlmostEqual(float(np.sum(pcr)), 100.0, places=4)

    def test_daily_hft_microstructure_proxies(self) -> None:
        from quant_models import (
            amihud_illiquidity,
            corwin_schultz_spread,
            kyles_lambda_proxy,
            order_flow_imbalance_proxy,
            ornstein_uhlenbeck_stats,
            yang_zhang_volatility,
        )

        rng = np.random.default_rng(7)
        n = 80
        # Mean-reverting OU log-price series (theta ~ 0.15 -> half-life ~ 4.3 days)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = x[i - 1] - 0.15 * x[i - 1] + rng.normal(0.0, 0.01)
        close = pd.Series(100.0 * np.exp(x))
        open_s = close * (1.0 + rng.normal(0.0, 0.003, size=n))
        high = np.maximum(open_s, close) * 1.012
        low = np.minimum(open_s, close) * 0.988
        vol = pd.Series(np.full(n, 500_000.0))

        yz = yang_zhang_volatility(open_s, high, low, close, window=20)
        cs = corwin_schultz_spread(high, low, window=20)
        am = amihud_illiquidity(close, vol, window=20)
        kl = kyles_lambda_proxy(open_s, close, vol, window=20)
        ofi = order_flow_imbalance_proxy(high, low, close, vol, window=10)
        ou = ornstein_uhlenbeck_stats(close, window=60)

        self.assertIsNotNone(yz)
        self.assertGreater(yz, 0.0)
        self.assertIsNotNone(cs)
        self.assertGreaterEqual(cs, 0.0)
        self.assertIsNotNone(am)
        self.assertGreater(am, 0.0)
        self.assertIsNotNone(kl)
        self.assertGreaterEqual(kl, 0.0)
        self.assertIsNotNone(ofi)
        self.assertTrue(-1.0 <= ofi <= 1.0)
        self.assertIsNotNone(ou["ou_half_life_days"])
        self.assertTrue(1.0 <= ou["ou_half_life_days"] <= 30.0)

    def test_almgren_chriss_cost_monotonicity(self) -> None:
        from costs import compute_almgren_chriss_cost

        liquid = compute_almgren_chriss_cost(
            "SWING", order_value_inr=100_000, avg_daily_turnover_cr=500.0, annual_vol_pct=20.0, corwin_schultz_bps=12.0
        )
        illiquid = compute_almgren_chriss_cost(
            "SWING", order_value_inr=100_000, avg_daily_turnover_cr=2.5, annual_vol_pct=45.0, corwin_schultz_bps=65.0
        )
        self.assertGreater(illiquid.total_roundtrip_pct, liquid.total_roundtrip_pct)
        self.assertGreater(illiquid.impact_component_pct, liquid.impact_component_pct)



    def test_http_client_per_host_403_circuit_breaker(self) -> None:
        from unittest.mock import MagicMock
        from config import ScrapingConfig
        from scrapers.http_client import PoliteHttpClient

        with tempfile.TemporaryDirectory() as td:
            client = PoliteHttpClient(
                ScrapingConfig(enable_disk_cache=False, respect_robots_txt=False),
                Path(td),
                host_403_circuit_threshold=2,
            )
            mock_resp = MagicMock()
            mock_resp.status_code = 403
            client.session.get = MagicMock(return_value=mock_resp)

            self.assertIsNone(client.get_bytes("https://api.example.test/a", delay_range=(0.0, 0.0), check_robots=False))
            self.assertIsNone(client.get_bytes("https://api.example.test/b", delay_range=(0.0, 0.0), check_robots=False))
            self.assertTrue(client.is_host_blocked("https://api.example.test/c"))
            # Third call must short-circuit with ZERO network call!
            self.assertIsNone(client.get_bytes("https://api.example.test/c", delay_range=(0.0, 0.0), check_robots=False))
            self.assertEqual(client.session.get.call_count, 2)




class TestReliabilityGatesV4(unittest.TestCase):
    """Verify Marc 5 v4.0 Swing reliability gates, NSE F&O lot compliance & IPO Analyzer."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._td.name)
        self.db_url = f"sqlite:///{self.tmpdir / 'v4_test.db'}"

    def tearDown(self) -> None:
        self._td.cleanup()

    @staticmethod
    def _make_clean_buy_analytics(ticker: str, cmp: float = 500.0, prev_close: float = 492.0, **tech_overrides) -> dict:
        tech = {
            "cmp": cmp,
            "prev_day_close": prev_close,
            "prev_day_high": 496.0,
            "prev_day_low": 488.0,
            "gap_pct": 0.3,
            "intraday_range_14d_pct": 2.2,
            "ema_20": 485.0,
            "sma_50": 465.0,
            "sma_200": 430.0,
            "rsi_14": 60.0,
            "macd_hist": 2.5,
            "atr_14": 12.0,
            "adx_14": 28.0,
            "plus_di_14": 30.0,
            "minus_di_14": 14.0,
            "supertrend_dir": "BULLISH",
            "vwap_zscore": 0.8,
            "avg_volume_20d": 600_000.0,
            "avg_turnover_cr": 30.0,
            "volume_ratio": 1.6,
            "support_level": 480.0,
            "resistance_level": 505.0,
            "trend_signal": "Strong Uptrend",
        }
        tech.update(tech_overrides)
        return {
            "company_name": f"{ticker} Ltd",
            "sector": "IT",
            "industry": "Software",
            "fin_type": "NON_FIN",
            "is_lender_bfsi": False,
            "is_capital_intensive": False,
            "is_asset_light": True,
            "is_cyclical": False,
            "is_fno_eligible": True,
            "in_fno_ban": False,
            "surveillance_flag": "NONE",
            "fundamentals": {
                "cmp": cmp,
                "debt_to_equity": 0.05,
                "operating_cash_flow": 500.0,
                "promoter_pledge_pct": 0.0,
            },
            "technicals": tech,
            "fundamental_score": 82.0,
            "technical_score": 84.0,
            "valuation": {
                "valuation_score": 76.0,
                "valuation_status": "Undervalued",
                "valuation_justification": "Strong FCF",
                "earnings_yield_pct": 6.5,
                "graham_number": 450.0,
            },
        }

    def test_overextension_and_event_calendar_block_swing(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            tickers = ["CLEAN", "SPIKE1D", "OVEREXT", "REBAL"]
            db.upsert_many("companies", [{"ticker": t, "company_name": f"{t} Ltd", "sector": "IT"} for t in tickers])
            analytics = {
                "CLEAN": self._make_clean_buy_analytics("CLEAN", cmp=500.0, prev_close=492.0),
                # +8.7% single-day jump (> 6.0% threshold)
                "SPIKE1D": self._make_clean_buy_analytics("SPIKE1D", cmp=500.0, prev_close=460.0),
                # High VWAP Z-score (> 2.2) + chart overextended
                "OVEREXT": self._make_clean_buy_analytics("OVEREXT", cmp=500.0, prev_close=492.0, vwap_zscore=2.8),
                # Index rebalancing event on run date
                "REBAL": self._make_clean_buy_analytics("REBAL", cmp=500.0, prev_close=492.0),
            }
            aud = pd.DataFrame([
                {"ticker": t, "confidence_score": 92.0, "field_completeness_pct": 95.0, "pledge_status": "VERIFIED_LOW"}
                for t in tickers
            ])
            chart_rows = [{"ticker": "OVEREXT", "verdict": "CAUTION_OVEREXTENDED"}]
            regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 13.0, 0.0, 1.0, "Bull")
            out = RankingEngine(PipelineConfig().scoring, db).run(
                run_date="2026-12-18",
                analytics=analytics,
                audit_df=aud,
                chart_rows=chart_rows,
                regime=regime,
                event_calendar={"ticker_events": {"REBAL": ["BSE Sensex Index Rebalancing (2026-12-18)"]}},
            )
            swing_buy_tickers = [r["ticker"] for r in out["swing_buy"]]
            self.assertIn("CLEAN", swing_buy_tickers)
            self.assertNotIn("SPIKE1D", swing_buy_tickers)
            self.assertNotIn("OVEREXT", swing_buy_tickers)
            self.assertNotIn("REBAL", swing_buy_tickers)
            # Verify gap invalidation & trailing stop guardrails appear in CLEAN rationale
            clean_row = next(r for r in out["swing_buy"] if r["ticker"] == "CLEAN")
            self.assertIn("cancel if open >", clean_row["rationale"])
            self.assertIn("+1R", clean_row["rationale"])
            self.assertIn("15d", clean_row["rationale"])
        finally:
            db.close()

    def test_directional_alignment_blocks_contradictory_swing(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            tickers = ["BADDI", "BADST", "SIDEWAYSSELL", "CLEANSELL"]
            db.upsert_many("companies", [{"ticker": t, "company_name": f"{t} Ltd", "sector": "IT"} for t in tickers])
            analytics = {
                # Strong Uptrend label but -DI > +DI when ADX >= 20 -> must block BUY
                "BADDI": self._make_clean_buy_analytics("BADDI", adx_14=32.0, plus_di_14=12.0, minus_di_14=31.0),
                # Bearish Supertrend -> must block BUY
                "BADST": self._make_clean_buy_analytics("BADST", supertrend_dir="BEARISH"),
                # Sideways / Transition -> must block SELL
                "SIDEWAYSSELL": {
                    **self._make_clean_buy_analytics(
                        "SIDEWAYSSELL", cmp=400.0, prev_close=405.0,
                        ema_20=415.0, sma_50=430.0, sma_200=450.0, rsi_14=42.0,
                        macd_hist=-2.0, adx_14=24.0, plus_di_14=12.0, minus_di_14=26.0,
                        supertrend_dir="BEARISH", trend_signal="Sideways / Transition",
                    ),
                    "fundamental_score": 25.0, "technical_score": 22.0,
                    "valuation": {"valuation_score": 20.0, "valuation_status": "Overvalued", "valuation_justification": "Rich", "earnings_yield_pct": 2.0, "graham_number": 200.0},
                },
                # Clean Downtrend + Bearish Supertrend + -DI >= +DI -> allowed SELL
                "CLEANSELL": {
                    **self._make_clean_buy_analytics(
                        "CLEANSELL", cmp=400.0, prev_close=406.0,
                        ema_20=418.0, sma_50=435.0, sma_200=460.0, rsi_14=38.0,
                        macd_hist=-3.0, adx_14=28.0, plus_di_14=11.0, minus_di_14=29.0,
                        supertrend_dir="BEARISH", trend_signal="Downtrend",
                    ),
                    "fundamental_score": 25.0, "technical_score": 20.0,
                    "valuation": {"valuation_score": 20.0, "valuation_status": "Overvalued", "valuation_justification": "Rich", "earnings_yield_pct": 2.0, "graham_number": 200.0},
                },
            }
            aud = pd.DataFrame([
                {"ticker": t, "confidence_score": 92.0, "field_completeness_pct": 95.0, "pledge_status": "VERIFIED_LOW"}
                for t in tickers
            ])
            regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 13.0, 0.0, 1.0, "Bull")
            out = RankingEngine(PipelineConfig().scoring, db).run(
                run_date="2026-12-18",
                analytics=analytics,
                audit_df=aud,
                chart_rows=[],
                regime=regime,
                fno_lot_sizes={"CLEANSELL": 250, "SIDEWAYSSELL": 250},
            )
            buy_tickers = [r["ticker"] for r in out["swing_buy"]]
            sell_tickers = [r["ticker"] for r in out["swing_sell"]]
            self.assertNotIn("BADDI", buy_tickers)
            self.assertNotIn("BADST", buy_tickers)
            self.assertNotIn("SIDEWAYSSELL", sell_tickers)
            self.assertIn("CLEANSELL", sell_tickers)
        finally:
            db.close()

    def test_active_open_swing_deduplication(self) -> None:
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [
                {"ticker": "OPENONE", "company_name": "Open One Ltd", "sector": "IT"},
                {"ticker": "FRESHONE", "company_name": "Fresh One Ltd", "sector": "IT"},
            ])
            # Seed an already-OPEN swing signal for OPENONE
            db.upsert_many("signal_outcomes", [{
                "signal_date": "2026-12-15",
                "ticker": "OPENONE",
                "horizon": "SWING",
                "signal": "BUY",
                "entry_price": 490.0,
                "stop_loss": 470.0,
                "target_1": 525.0,
                "barrier_outcome": "OPEN",
                "evaluated_as_of": "2026-12-17",
            }])
            analytics = {
                "OPENONE": self._make_clean_buy_analytics("OPENONE"),
                "FRESHONE": self._make_clean_buy_analytics("FRESHONE"),
            }
            aud = pd.DataFrame([
                {"ticker": "OPENONE", "confidence_score": 92.0, "field_completeness_pct": 95.0, "pledge_status": "VERIFIED_LOW"},
                {"ticker": "FRESHONE", "confidence_score": 92.0, "field_completeness_pct": 95.0, "pledge_status": "VERIFIED_LOW"},
            ])
            regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 13.0, 0.0, 1.0, "Bull")
            out = RankingEngine(PipelineConfig().scoring, db).run(
                run_date="2026-12-18", analytics=analytics, audit_df=aud, chart_rows=[], regime=regime
            )
            buy_tickers = [r["ticker"] for r in out["swing_buy"]]
            self.assertNotIn("OPENONE", buy_tickers)
            self.assertIn("FRESHONE", buy_tickers)
        finally:
            db.close()

    def test_fno_lot_size_parser_and_margin_compliance(self) -> None:
        from unittest.mock import MagicMock
        from scrapers.nse_bhavcopy import NSEBhavcopyClient

        sample_csv = (
            "UNDERLYING,SYMBOL,DEC-26,JAN-27,FEB-27\n"
            "NIFTY 50,NIFTY,75,75,75\n"
            "INFOSYS LIMITED,INFY,400,400,400\n"
            "TRENT LIMITED,TRENT,100,100,100\n"
        ).encode("utf-8")
        mock_http = MagicMock()
        mock_http.get_text.return_value = sample_csv.decode("utf-8")
        client = NSEBhavcopyClient(mock_http)
        lots = client.fetch_fno_lot_sizes()
        self.assertIsNotNone(lots)
        self.assertEqual(lots["INFY"], 400)
        self.assertEqual(lots["TRENT"], 100)
        self.assertNotIn("NIFTY", lots)

        # Verify non-F&O SELL produces EXIT LONG ONLY with qty_per_1l = 0, while F&O SELL computes lot & margin
        db = DatabaseManager(self.db_url)
        try:
            db.upsert_many("companies", [
                {"ticker": "FNOSELL", "company_name": "FnO Sell Ltd", "sector": "IT"},
                {"ticker": "CASHSELL", "company_name": "Cash Sell Ltd", "sector": "IT"},
            ])
            sell_base = {
                **self._make_clean_buy_analytics(
                    "FNOSELL", cmp=400.0, prev_close=406.0,
                    ema_20=418.0, sma_50=435.0, sma_200=460.0, rsi_14=38.0,
                    macd_hist=-3.0, adx_14=28.0, plus_di_14=11.0, minus_di_14=29.0,
                    supertrend_dir="BEARISH", trend_signal="Downtrend",
                ),
                "fundamental_score": 25.0, "technical_score": 20.0,
                "valuation": {"valuation_score": 20.0, "valuation_status": "Overvalued", "valuation_justification": "Rich", "earnings_yield_pct": 2.0, "graham_number": 200.0},
            }
            cash_sell = {**sell_base, "company_name": "Cash Sell Ltd", "is_fno_eligible": False}
            aud = pd.DataFrame([
                {"ticker": "FNOSELL", "confidence_score": 92.0, "field_completeness_pct": 95.0, "pledge_status": "VERIFIED_LOW"},
                {"ticker": "CASHSELL", "confidence_score": 92.0, "field_completeness_pct": 95.0, "pledge_status": "VERIFIED_LOW"},
            ])
            regime = MarketRegime("RISK_ON_BULL", 24000.0, 23500.0, 22500.0, 13.0, 0.0, 1.0, "Bull")
            out = RankingEngine(PipelineConfig().scoring, db).run(
                run_date="2026-12-18",
                analytics={"FNOSELL": sell_base, "CASHSELL": cash_sell},
                audit_df=aud,
                chart_rows=[],
                regime=regime,
                fno_lot_sizes={"FNOSELL": 300},
            )
            by_t = {r["ticker"]: r for r in out["swing_sell"]}
            self.assertEqual(by_t["FNOSELL"]["qty_per_1l"], 300)
            self.assertIn("Lot 300", by_t["FNOSELL"]["fno_note"])
            self.assertIn("margin", by_t["FNOSELL"]["fno_note"].lower())
            self.assertEqual(by_t["CASHSELL"]["qty_per_1l"], 0)
            self.assertIn("EXIT LONG ONLY", by_t["CASHSELL"]["fno_note"].upper())
        finally:
            db.close()

    def test_ipo_analyzer_five_pillars_and_risk_flags(self) -> None:
        from ipo_analyzer import IPOAnalyzer

        analyzer = IPOAnalyzer()
        demo = analyzer.run(run_date="2026-12-18", demo=True)
        self.assertTrue(demo["enabled"])
        self.assertEqual(demo["total"], 3)
        self.assertGreaterEqual(demo["subscribe_count"], 1)
        self.assertGreaterEqual(demo["avoid_count"], 1)

        # Red-flag SME IPO: negative OCF, 85% OFS, loss-making (negative P/E) -> must be AVOID with risk flags
        bad = analyzer.evaluate_single({
            "company_name": "Risky SME Co",
            "segment": "SME",
            "sector": "Chemicals",
            "price_band_low": 95,
            "price_band_high": 100,
            "lot_size": 1200,
            "issue_size_cr": 40,
            "fresh_issue_cr": 6,
            "ofs_cr": 34,
            "pe_upper": -15.0,
            "peer_avg_pe": 25.0,
            "rev_cagr_3y_pct": 5.0,
            "pat_cagr_3y_pct": -10.0,
            "roe_pct": -4.0,
            "roce_pct": 2.0,
            "debt_to_equity_post": 1.8,
            "ocf_positive": False,
            "promoter_holding_post_pct": 42.0,
            "qib_sub_x": 0.4,
            "nii_sub_x": 0.8,
            "retail_sub_x": 1.2,
            "gmp_pct": 2.0,
            "anchor_quality": "WEAK",
        })
        self.assertEqual(bad["bucket"], "AVOID")
        self.assertEqual(bad["min_investment_inr"], 120_000.0)
        flags_joined = " | ".join(bad["risk_flags"]).lower()
        self.assertIn("ofs", flags_joined)
        self.assertIn("operating cash flow", flags_joined)
        self.assertIn("sme", flags_joined)


if __name__ == "__main__":
    unittest.main()
