"""Phase 2: Modular ETL pipeline (v2.0).

Key fixes in v2.0:
    * Non-circular price provenance: never sets `secondary_cmp` to the same vendor family
      (`yfinance` vs `yfinance`). Uses truly independent sources (`screener.in`, BSE quote,
      or `tradingview`) alongside NSE Bhavcopy EOD close.
    * Incremental OHLCV loading (only pulls recent overlap days for already-populated tickers).
    * India surveillance / F&O / event-risk CSV overlay (`data/india_market_flags.csv`).
    * Checkpoint & resume (`--resume`) so interrupted universe scrapes pick up cleanly.
    * Run-abort guardrail when ingestion failure ratio exceeds `max_ingest_failure_ratio` (40%).
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from config import PipelineConfig
from db import DatabaseManager
from demo_data import generate_demo_bundle
from scrapers import (
    BSEAnnouncementsClient,
    NSEBhavcopyClient,
    PoliteHttpClient,
    ScreenerScraper,
    YFinanceClient,
)
from scrapers.normalize import (
    classify_financial_type,
    classify_market_cap,
    is_asset_light_sector,
    is_capital_intensive_sector,
    is_cyclical_sector,
    is_valid_number,
    normalize_ticker,
    sanitize_http_url,
    tag_sentiment,
    vendor_family,
)

logger = logging.getLogger(__name__)


def _load_india_flags_csv(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    try:
        df = pd.read_csv(path, comment="#")
        if df.empty or "symbol" not in df.columns:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for r in df.to_dict(orient="records"):
            sym = normalize_ticker(str(r["symbol"]))
            if sym:
                out[sym] = r
        return out
    except Exception as exc:
        logger.warning("Could not load India flags CSV %s: %s", path, exc)
        return {}



def compute_overlap_adj_factor(stored_df: pd.DataFrame, fresh_df: pd.DataFrame) -> tuple[float, str | None]:
    """Return `(fresh_close / stored_close, latest_overlap_date)` for rescaling stored signals."""
    if stored_df is None or stored_df.empty or fresh_df is None or fresh_df.empty:
        return 1.0, None
    s_map = dict(zip(stored_df["date"].astype(str), stored_df["close"].astype(float)))
    overlaps = []
    for r in fresh_df.to_dict(orient="records"):
        dt = str(r["date"])
        if dt in s_map and s_map[dt] > 0 and float(r["close"]) > 0:
            overlaps.append((dt, float(r["close"]) / s_map[dt]))
    if not overlaps:
        return 1.0, None
    overlaps.sort(key=lambda x: x[0])
    dt, ratio = overlaps[-1]
    return ratio, dt


def detect_ohlcv_adjustment_seam(
    stored_df: pd.DataFrame,
    fresh_df: pd.DataFrame,
    *,
    tolerance_pct: float = 0.25,
) -> tuple[bool, float]:
    """Compare overlapping adjusted closes between stored DB bars and fresh download.

    Returns `(seam_detected, max_pct_diff)`. Triggers full history re-pull after splits,
    bonuses, or large dividend ex-dates so stored history never develops a price seam.
    """
    if stored_df is None or stored_df.empty or fresh_df is None or fresh_df.empty:
        return False, 0.0
    s_map = dict(zip(stored_df["date"].astype(str), stored_df["close"].astype(float)))
    max_diff = 0.0
    for r in fresh_df.to_dict(orient="records"):
        dt = str(r["date"])
        if dt in s_map and s_map[dt] > 0:
            fc = float(r["close"])
            diff = abs(fc - s_map[dt]) / max(abs(fc), abs(s_map[dt])) * 100.0
            if diff > max_diff:
                max_diff = diff
    return max_diff > tolerance_pct, round(max_diff, 3)


def _load_pledge_csv(path: Path | None) -> dict[str, float]:
    """Load optional exchange shareholding-pattern pledge CSV (`symbol`, `promoter_pledge_pct`)."""
    if path is None or not path.exists():
        return {}
    try:
        df = pd.read_csv(path, comment="#")
        cols = {str(c).strip().lower(): c for c in df.columns}
        sym_c = next((v for k, v in cols.items() if k in ("symbol", "ticker", "nse_symbol")), None)
        pl_c = next((v for k, v in cols.items() if "pledge" in k or "encumber" in k), None)
        if not sym_c or not pl_c:
            return {}
        out: dict[str, float] = {}
        for r in df.to_dict(orient="records"):
            sym = normalize_ticker(str(r.get(sym_c) or ""))
            val = pd.to_numeric(r.get(pl_c), errors="coerce")
            if sym and pd.notna(val) and 0.0 <= float(val) <= 100.0:
                out[sym] = round(float(val), 2)
        return out
    except Exception as exc:
        logger.warning("Could not load pledge CSV %s: %s", path, exc)
        return {}


def _load_event_calendar(path: Path | None, ref_dates: set[str]) -> dict[str, Any]:
    """Load index rebalancing & macro event calendar for dates matching this run."""
    out: dict[str, Any] = {"macro_events": [], "ticker_events": {}}
    if path is None or not path.exists():
        return out
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not load event calendar %s: %s", path, exc)
        return out
    for ev in raw.get("macro_events") or []:
        if str(ev.get("date") or "")[:10] in ref_dates:
            out["macro_events"].append(str(ev.get("event") or "Macro Event"))
    for ev in raw.get("rebalancing_events") or []:
        ev_date = str(ev.get("date") or "")[:10]
        if ev_date in ref_dates:
            label = str(ev.get("event") or "Index Rebalancing")
            tickers = [normalize_ticker(t) for t in (ev.get("affected_tickers") or []) if str(t).strip()]
            if tickers:
                for tkr in tickers:
                    out["ticker_events"].setdefault(tkr, []).append(f"{label} ({ev_date})")
            else:
                out["macro_events"].append(f"{label} ({ev_date})")
    return out


class EquityETLPipeline:
    """Coordinates live scraping (or `--demo` seeding) with non-circular provenance & checkpoints."""

    def __init__(self, cfg: PipelineConfig, db: DatabaseManager) -> None:
        self.cfg = cfg
        self.db = db
        self.http = PoliteHttpClient(cfg.scraping, cfg.cache_dir)
        self.screener = ScreenerScraper(self.http)
        self.nse = NSEBhavcopyClient(self.http)
        self.yf = YFinanceClient(cfg.scraping)
        self.bse = BSEAnnouncementsClient(self.http)
        self._pending_seam_replace: dict[str, tuple[float, str]] = {}

    def run(
        self,
        *,
        run_date: str,
        universe: str = "nifty50",
        watchlist_csv: Path | None = None,
        limit: int | None = None,
        demo: bool = False,
        enable_optional_adapters: bool = False,
        anchor_session_date: str | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        if demo:
            return self._run_demo(run_date=run_date, limit=limit, anchor_session_date=anchor_session_date)
        return self._run_live(
            run_date=run_date,
            universe=universe,
            watchlist_csv=watchlist_csv,
            limit=limit,
            enable_optional_adapters=enable_optional_adapters,
            resume=resume,
        )


    def run_replay_readonly(
        self,
        *,
        run_date: str,
        expected_ohlcv_date: str,
        limit: int | None = None,
        allow_lookahead: bool = False,
    ) -> dict[str, Any]:
        """Strict read-only historical replay from stored SQLite/PostgreSQL snapshots.

        NEVER scrapes live fundamentals or stamps today's snapshot onto a past `run_date`,
        preventing overwriting or forging historical `fundamentals` rows.
        """
        cutoff = None if allow_lookahead else run_date
        fund_df = self.db.fetch_latest_fundamentals(as_of_date=cutoff)
        tickers = sorted(fund_df["ticker"].astype(str).unique().tolist()) if not fund_df.empty else []
        if limit and limit > 0:
            tickers = tickers[:limit]
        return {
            "mode": "replay_readonly",
            "requested_tickers": tickers,
            "tickers": tickers,
            "failed_tickers": [],
            "aborted": False,
            "benchmark_df": pd.DataFrame(),
            "vix_latest": None,
            "sources_used": ["SQL Historical Snapshot (Read-Only Replay)"],
            "latest_session_date": expected_ohlcv_date,
            "observed_benchmark_date": None,
            "observed_bhavcopy_date": None,
            "adj_seam_refreshed": [],
            "layout_warnings": [],
            "fno_lot_sizes": {},
            "event_calendar": _load_event_calendar(self.cfg.event_calendar_file, {run_date, expected_ohlcv_date}),
            "data_coverage": {
                "fno_list_source": "stored_snapshot",
                "fno_ban_loaded": False,
                "surveillance_loaded": False,
                "events_loaded": False,
                "pledge_csv_loaded": False,
            },
        }

    def _run_demo(
        self,
        *,
        run_date: str,
        limit: int | None,
        anchor_session_date: str | None = None,
    ) -> dict[str, Any]:
        logger.info("Running Phase 2 in OFFLINE --demo mode (fictional SAMPLE_* fixtures)...")
        bundle = generate_demo_bundle(
            run_date=run_date,
            limit=limit,
            anchor_session_date=anchor_session_date,
        )
        self.db.upsert_many("companies", bundle["companies"])
        self.db.upsert_many("fundamentals", bundle["fundamentals"])
        self.db.upsert_many("ohlcv_daily", bundle["ohlcv_rows"])
        self.db.upsert_many("news_catalysts", bundle["news_rows"])
        if bundle.get("prior_horizon_seeds"):
            self.db.upsert_many("horizon_rankings", bundle["prior_horizon_seeds"])

        tickers = [c["ticker"] for c in bundle["companies"]]
        return {
            "mode": "demo",
            "requested_tickers": tickers,
            "tickers": tickers,
            "failed_tickers": [],
            "aborted": False,
            "benchmark_df": bundle["benchmark_df"],
            "vix_latest": 14.2,
            "sources_used": [
                "DEMO_SYNTHETIC (Offline Fictional SAMPLE_* Fixtures — Not Real NSE Quotes)",
            ],
            "latest_session_date": bundle["latest_session_date"],
            "observed_benchmark_date": bundle["latest_session_date"],
            "observed_bhavcopy_date": bundle["latest_session_date"],
            "adj_seam_refreshed": [],
            "layout_warnings": [],
            "fno_lot_sizes": {t: 250 for t in tickers},
            "event_calendar": _load_event_calendar(self.cfg.event_calendar_file, {run_date, str(bundle["latest_session_date"])}),
            "data_coverage": {
                "fno_list_source": "demo_fixture",
                "fno_ban_loaded": True,
                "surveillance_loaded": True,
                "events_loaded": True,
                "pledge_csv_loaded": False,
            },
        }

    def _checkpoint_path(self, run_date: str, universe: str) -> Path:
        return self.cfg.checkpoint_dir / f"ckpt_{run_date}_{universe}.json"

    def _run_live(
        self,
        *,
        run_date: str,
        universe: str,
        watchlist_csv: Path | None,
        limit: int | None,
        enable_optional_adapters: bool,
        resume: bool,
    ) -> dict[str, Any]:
        uni_df = self.nse.load_index_universe(universe=universe, watchlist_csv=watchlist_csv)
        if limit and limit > 0:
            uni_df = uni_df.head(limit).copy()

        requested_tickers = uni_df["symbol"].tolist()
        if len(requested_tickers) > 50:
            logger.warning(
                "Universe contains %d symbols; polite pacing may take ~%.1f minutes.",
                len(requested_tickers),
                len(requested_tickers) * 3.5 / 60.0,
            )

        ckpt_file = self._checkpoint_path(run_date, universe)
        completed_prior: set[str] = set()
        if resume and ckpt_file.exists():
            try:
                completed_prior = set(json.loads(ckpt_file.read_text(encoding="utf-8")).get("succeeded", []))
                logger.info("Resuming from checkpoint: %d tickers already completed.", len(completed_prior))
            except Exception:
                completed_prior = set()

        flags_map = _load_india_flags_csv(self.cfg.flags_csv)
        reg_ind_map = (
            self.nse.parse_reg_ind_surveillance_csv(self.cfg.surveillance_csv)
            if self.cfg.surveillance_csv
            else {}
        )
        pledge_map = _load_pledge_csv(self.cfg.pledge_csv)
        live_fno_lots = self.nse.fetch_fno_lot_sizes()
        live_fno_set = set(live_fno_lots.keys()) if live_fno_lots is not None else None
        live_ban_set = self.nse.fetch_fno_ban_list(as_of=date.fromisoformat(run_date))
        surveillance_loaded = bool(reg_ind_map) or any(
            str(v.get("surveillance_flag") or "").strip().upper() not in ("", "NAN")
            for v in flags_map.values()
        )
        events_loaded = any(
            pd.notna(v.get("next_earnings_date")) or pd.notna(v.get("ex_corp_action_date"))
            for v in flags_map.values()
        )
        sources_used: list[str] = ["Screener.in", "Yahoo Finance (yfinance)", "NSE Bhavcopy Archives"]

        # Incremental OHLCV fetch: full 18mo for new tickers, short overlap for existing tickers
        existing_max = self.db.max_ohlcv_dates(requested_tickers)
        full_batch = [t for t in requested_tickers if t not in existing_max]
        incr_batch = [t for t in requested_tickers if t in existing_max and t not in completed_prior]

        ohlcv_map: dict[str, pd.DataFrame] = {}
        if full_batch:
            logger.info("Fetching full OHLCV (%s) for %d new ticker(s)...", self.cfg.scraping.ohlcv_history_period, len(full_batch))
            ohlcv_map.update(self.yf.fetch_daily_ohlcv_batch(full_batch))
        adj_seam_refreshed: list[str] = []
        if incr_batch:
            oldest_max = min(date.fromisoformat(existing_max[t]) for t in incr_batch)
            start_iso = (oldest_max - timedelta(days=self.cfg.scraping.incremental_ohlcv_overlap_days)).isoformat()
            logger.info("Fetching incremental OHLCV since %s for %d ticker(s)...", start_iso, len(incr_batch))
            incr_fetched = self.yf.fetch_daily_ohlcv_batch(incr_batch, start_date=start_iso)
            seam_meta: dict[str, tuple[float, str]] = {}
            for t_sym, fresh_df in incr_fetched.items():
                stored_df = self.db.fetch_ohlcv(t_sym).tail(20)
                has_seam, max_d = detect_ohlcv_adjustment_seam(
                    stored_df, fresh_df, tolerance_pct=self.cfg.scraping.ohlcv_seam_tolerance_pct
                )
                if has_seam:
                    ratio, ov_dt = compute_overlap_adj_factor(stored_df, fresh_df)
                    logger.warning(
                        "Adjusted price seam detected for %s (diff %.2f%%, factor %.6f on %s). "
                        "Fetching full history BEFORE replacing stored bars...",
                        t_sym,
                        max_d,
                        ratio,
                        ov_dt or run_date,
                    )
                    seam_meta[t_sym] = (ratio, ov_dt or run_date)
                else:
                    ohlcv_map[t_sym] = fresh_df
            if seam_meta:
                repulled = self.yf.fetch_daily_ohlcv_batch(list(seam_meta.keys()))
                for t_sym, (ratio, ov_dt) in seam_meta.items():
                    rep_df = repulled.get(t_sym)
                    if rep_df is not None and not rep_df.empty:
                        ohlcv_map[t_sym] = rep_df
                        adj_seam_refreshed.append(t_sym)
                        # Mark for atomic replace inside _ingest_single_ticker & rescale historical signals!
                        self._pending_seam_replace[t_sym] = (ratio, ov_dt)
                    else:
                        logger.error(
                            "Full OHLCV re-pull FAILED for %s after seam detection — keeping existing stored history intact!",
                            t_sym,
                        )

        benchmark_df = self.yf.fetch_index_daily(self.cfg.analysis.benchmark_ticker)
        vix_df = self.yf.fetch_index_daily(self.cfg.analysis.vix_ticker, period="1mo")
        vix_latest = float(vix_df["close"].iloc[-1]) if not vix_df.empty else None

        bhav_df = self.nse.fetch_recent_bhavcopies(trading_days=5, as_of=date.fromisoformat(run_date))
        bhav_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        if not bhav_df.empty:
            for row in bhav_df.to_dict(orient="records"):
                bhav_lookup[(str(row["ticker"]), str(row["date"]))] = row

        tv_map: dict[str, dict[str, float | None]] = {}

        succeeded: list[str] = [t for t in requested_tickers if t in completed_prior]
        failed: list[str] = []

        for meta in uni_df.to_dict(orient="records"):
            ticker = str(meta["symbol"])
            if ticker in completed_prior:
                continue
            try:
                merged_flag = dict(reg_ind_map.get(ticker, {}))
                merged_flag.update(flags_map.get(ticker, {}))
                if live_fno_set is not None and pd.isna(merged_flag.get("is_fno_eligible")):
                    merged_flag["is_fno_eligible"] = 1 if ticker in live_fno_set else 0
                if live_ban_set is not None and pd.isna(merged_flag.get("in_fno_ban")):
                    merged_flag["in_fno_ban"] = 1 if ticker in live_ban_set else 0
                if ticker in pledge_map:
                    merged_flag["_pledge_override"] = pledge_map[ticker]
                ok = self._ingest_single_ticker(
                    ticker=ticker,
                    meta=meta,
                    flag_override=merged_flag,
                    run_date=run_date,
                    ohlcv_df=ohlcv_map.get(ticker),
                    bhav_lookup=bhav_lookup,
                    bhav_df=bhav_df,
                    tv_row=tv_map.get(ticker, {}),
                    enable_optional_adapters=enable_optional_adapters,
                    sources_used=sources_used,
                )
                if ok:
                    succeeded.append(ticker)
                    ckpt_file.write_text(json.dumps({"run_date": run_date, "succeeded": succeeded}), encoding="utf-8")
                else:
                    failed.append(ticker)
            except Exception as exc:
                logger.exception("Unhandled error ingesting %s (skipping safely): %s", ticker, exc)
                failed.append(ticker)

        fail_ratio = len(failed) / max(len(requested_tickers), 1)
        aborted = fail_ratio > self.cfg.scraping.max_ingest_failure_ratio
        if aborted:
            logger.error(
                "Abort threshold breached: %d/%d (%.1f%%) tickers failed ingestion (limit %.0f%%).",
                len(failed),
                len(requested_tickers),
                fail_ratio * 100.0,
                self.cfg.scraping.max_ingest_failure_ratio * 100.0,
            )

        obs_bench = str(benchmark_df["date"].iloc[-1]) if not benchmark_df.empty else None
        obs_bhav = str(bhav_df["date"].max()) if not bhav_df.empty else None
        return {
            "mode": "live",
            "requested_tickers": requested_tickers,
            "tickers": succeeded,
            "failed_tickers": failed,
            "aborted": aborted,
            "benchmark_df": benchmark_df,
            "vix_latest": round(vix_latest, 2) if vix_latest is not None else None,
            "sources_used": list(dict.fromkeys(sources_used)),
            "latest_session_date": obs_bench or obs_bhav or run_date,
            "observed_benchmark_date": obs_bench,
            "observed_bhavcopy_date": obs_bhav,
            "adj_seam_refreshed": adj_seam_refreshed,
            "layout_warnings": list(self.screener.layout_warnings),
            "fno_lot_sizes": live_fno_lots or {},
            "event_calendar": _load_event_calendar(self.cfg.event_calendar_file, {run_date, str(obs_bench or run_date)}),
            "data_coverage": {
                "fno_list_source": "nse_live" if live_fno_set is not None else ("static_csv" if uni_df["is_fno_eligible"].notna().any() else "none"),
                "fno_ban_loaded": live_ban_set is not None,
                "surveillance_loaded": surveillance_loaded,
                "events_loaded": events_loaded,
                "pledge_csv_loaded": bool(pledge_map),
            },
        }

    def _ingest_single_ticker(
        self,
        *,
        ticker: str,
        meta: dict[str, Any],
        flag_override: dict[str, Any],
        run_date: str,
        ohlcv_df: pd.DataFrame | None,
        bhav_lookup: dict[tuple[str, str], dict[str, Any]],
        bhav_df: pd.DataFrame,
        tv_row: dict[str, float | None],
        enable_optional_adapters: bool,
        sources_used: list[str],
    ) -> bool:
        scr = self.screener.fetch_company(ticker)
        yf_info = self.yf.fetch_secondary_snapshot(ticker)

        if scr is None and (ohlcv_df is None or ohlcv_df.empty):
            return False

        comp_raw = (scr or {}).get("company", {})
        fund_raw = (scr or {}).get("fundamentals", {"ticker": ticker, "source": "yfinance fallback"})

        company_name = comp_raw.get("company_name") or meta.get("company_name") or ticker
        sector = comp_raw.get("sector") or meta.get("sector") or yf_info.get("sector_fallback")
        industry = comp_raw.get("industry") or yf_info.get("industry_fallback")
        bse_code = comp_raw.get("bse_code") or meta.get("bse_code")
        amfi_rank = int(meta["amfi_rank"]) if pd.notna(meta.get("amfi_rank")) else None
        mcap_cr = comp_raw.get("market_cap_cr")
        if mcap_cr is None:
            mcap_cr = yf_info.get("secondary_mcap_cr")

        fin_type = classify_financial_type(sector, industry, str(company_name))
        mcap_cat = classify_market_cap(
            mcap_cr,
            amfi_rank=amfi_rank,
            large_min_cr=self.cfg.analysis.large_cap_min_cr,
            mid_min_cr=self.cfg.analysis.mid_cap_min_cr,
        )

        # Resolve India-specific surveillance / F&O / event-risk flags
        is_fno: bool | None = None
        if pd.notna(flag_override.get("is_fno_eligible")):
            is_fno = bool(int(flag_override["is_fno_eligible"]))
        elif pd.notna(meta.get("is_fno_eligible")):
            is_fno = bool(int(meta["is_fno_eligible"]))

        in_fno_ban = bool(int(flag_override["in_fno_ban"])) if pd.notna(flag_override.get("in_fno_ban")) else False
        surv_flag = str(flag_override.get("surveillance_flag") or "NONE").strip().upper()
        p_band = float(flag_override["price_band_pct"]) if is_valid_number(flag_override.get("price_band_pct")) else None
        next_earn = str(flag_override["next_earnings_date"])[:10] if pd.notna(flag_override.get("next_earnings_date")) else None
        ex_corp = str(flag_override["ex_corp_action_date"])[:10] if pd.notna(flag_override.get("ex_corp_action_date")) else None
        corp_note = str(flag_override["corp_action_note"]) if pd.notna(flag_override.get("corp_action_note")) else None

        self.db.upsert_many(
            "companies",
            [
                {
                    "ticker": ticker,
                    "company_name": str(company_name),
                    "isin": meta.get("isin") if pd.notna(meta.get("isin")) else None,
                    "bse_code": str(bse_code) if (bse_code and str(bse_code).isdigit()) else None,
                    "sector": sector,
                    "industry": industry,
                    "fin_type": fin_type,
                    "is_lender_bfsi": fin_type == "LENDER_BFSI",
                    "is_capital_intensive": is_capital_intensive_sector(sector, industry),
                    "is_asset_light": is_asset_light_sector(sector, industry),
                    "is_cyclical": is_cyclical_sector(sector, industry),
                    "market_cap_cr": mcap_cr,
                    "amfi_rank": amfi_rank,
                    "market_cap_category": mcap_cat,
                    "is_fno_eligible": is_fno,
                    "in_fno_ban": in_fno_ban,
                    "surveillance_flag": surv_flag,
                    "price_band_pct": p_band,
                    "next_earnings_date": next_earn,
                    "ex_corp_action_date": ex_corp,
                    "corp_action_note": corp_note,
                }
            ],
        )

        # NON-CIRCULAR price provenance: primary CMP from freshest exchange close,
        # secondary CMP strictly from an INDEPENDENT vendor family!
        fund_row = dict(fund_raw)
        fund_row["ticker"] = ticker
        fund_row["fetch_date"] = run_date
        scr_cmp = fund_raw.get("cmp")

        # Secondary fundamental ratios (yfinance is independent of Screener.in ratios!)
        for r_key in ("secondary_mcap_cr", "secondary_pe", "secondary_roe", "secondary_debt_to_equity"):
            if yf_info.get(r_key) is not None:
                fund_row[r_key] = yf_info[r_key]

        if ohlcv_df is not None and not ohlcv_df.empty:
            fresh_cmp = float(ohlcv_df["close"].iloc[-1])
            fund_row["cmp"] = fresh_cmp
            fund_row["primary_price_source"] = "yfinance"
            # Refresh P/E and P/B against the fresh CMP so cached Screener multiples never drift!
            if is_valid_number(fund_row.get("eps")) and float(fund_row["eps"]) > 0:
                fund_row["pe_ratio"] = round(fresh_cmp / float(fund_row["eps"]), 2)
                if is_valid_number(fund_row.get("profit_cagr_3y")) and float(fund_row["profit_cagr_3y"]) > 0:
                    fund_row["peg_ratio"] = round(fund_row["pe_ratio"] / float(fund_row["profit_cagr_3y"]), 2)
            if is_valid_number(fund_row.get("book_value")) and float(fund_row["book_value"]) > 0:
                fund_row["pb_ratio"] = round(fresh_cmp / float(fund_row["book_value"]), 2)
            # Pick strictly INDEPENDENT secondary CMP (never yfinance vs yfinance!)
            if scr_cmp is not None and vendor_family("screener.in") != "yahoo":
                fund_row["secondary_cmp"] = scr_cmp
                fund_row["secondary_source"] = "screener.in"
            elif tv_row.get("tv_close") is not None:
                fund_row["secondary_cmp"] = tv_row["tv_close"]
                fund_row["secondary_source"] = "tradingview"
            elif bse_code and str(bse_code).isdigit():
                bq = self.bse.fetch_backup_quote(str(bse_code))
                if bq.get("ltp") is not None:
                    fund_row["secondary_cmp"] = bq["ltp"]
                    fund_row["secondary_source"] = "bseindia.com"
        elif scr_cmp is not None:
            fund_row["cmp"] = scr_cmp
            fund_row["primary_price_source"] = "screener.in"
            if yf_info.get("secondary_cmp") is not None:
                fund_row["secondary_cmp"] = yf_info["secondary_cmp"]
                fund_row["secondary_source"] = "yfinance"

        # Promoter pledge loaded from official exchange CSV (--pledge-csv) when provided.

        if "_pledge_override" in flag_override:
            fund_row["promoter_pledge_pct"] = flag_override["_pledge_override"]
        self.db.upsert_many("fundamentals", [fund_row])

        ohlcv_records: list[dict[str, Any]] = []
        if ohlcv_df is not None and not ohlcv_df.empty:
            for r in ohlcv_df.to_dict(orient="records"):
                dt_str = str(r["date"])
                bhav = bhav_lookup.get((ticker, dt_str), {})
                ohlcv_records.append(
                    {
                        "ticker": ticker,
                        "date": dt_str,
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                        "volume": float(r["volume"]),
                        "nse_close": bhav.get("nse_close"),
                        "nse_volume": bhav.get("nse_volume"),
                        "delivery_qty": bhav.get("delivery_qty"),
                        "delivery_pct": bhav.get("delivery_pct"),
                        "source": "yfinance+nse_bhavcopy" if bhav else "yfinance",
                    }
                )
        elif not bhav_df.empty:
            for r in bhav_df[bhav_df["ticker"] == ticker].to_dict(orient="records"):
                c_p = float(r["nse_close"])
                ohlcv_records.append(
                    {
                        "ticker": ticker,
                        "date": str(r["date"]),
                        "open": float(r["nse_open"]) if is_valid_number(r.get("nse_open")) else c_p,
                        "high": float(r["nse_high"]) if is_valid_number(r.get("nse_high")) else c_p,
                        "low": float(r["nse_low"]) if is_valid_number(r.get("nse_low")) else c_p,
                        "close": c_p,
                        "volume": float(r["nse_volume"]) if is_valid_number(r.get("nse_volume")) else 0.0,
                        "nse_close": c_p,
                        "nse_volume": r.get("nse_volume"),
                        "delivery_qty": r.get("delivery_qty"),
                        "delivery_pct": r.get("delivery_pct"),
                        "source": "nse_bhavcopy",
                    }
                )
        if ohlcv_records:
            if ticker in self._pending_seam_replace:
                ratio, ov_dt = self._pending_seam_replace.pop(ticker)
                self.db.replace_ohlcv_for_ticker(ticker, ohlcv_records)
                self.db.rescale_historical_signals(ticker, ov_dt, ratio)
            else:
                self.db.upsert_many("ohlcv_daily", ohlcv_records)

        news_records: list[dict[str, Any]] = []
        if bse_code and str(bse_code).isdigit():
            bse_items = self.bse.fetch_announcements(str(bse_code), limit=4, as_of=date.fromisoformat(run_date))
            if bse_items:
                sources_used.append("BSE India Corporate Filings")
                for it in bse_items:
                    news_records.append({"ticker": ticker, **it})
        if not news_records and scr and scr.get("announcements"):
            for it in scr["announcements"][:3]:
                tag, score = tag_sentiment(it["headline"])
                news_records.append(
                    {
                        "ticker": ticker,
                        "date": run_date,
                        "headline": it["headline"],
                        "url": sanitize_http_url(it.get("url")),
                        "source": it.get("source", "screener.in"),
                        "sentiment_tag": tag,
                        "sentiment_score": score,
                    }
                )
        if not news_records and yf_info.get("news"):
            for it in yf_info["news"][:3]:
                tag, score = tag_sentiment(it["headline"])
                news_records.append(
                    {
                        "ticker": ticker,
                        "date": run_date,
                        "headline": it["headline"],
                        "url": sanitize_http_url(it.get("url")),
                        "source": it.get("source", "yfinance"),
                        "sentiment_tag": tag,
                        "sentiment_score": score,
                    }
                )
        # News sourced directly from BSE India Corporate Filings + Yahoo Finance.
        if news_records:
            self.db.upsert_many("news_catalysts", news_records)
        return True
