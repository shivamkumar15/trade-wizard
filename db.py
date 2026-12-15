"""Phase 1: Normalized SQL database layer (v2.0) with versioned migrations & bulk upserts.

Primary engine: SQLAlchemy 2.0 (SQLite default, drop-in PostgreSQL via `DATABASE_URL`).
Offline compatibility note: Includes a minimal stdlib `sqlite3` shim strictly for minimal
environments without SQLAlchemy installed; production deployments should install
`SQLAlchemy==2.0.36` (and use Alembic for collaborative production schema changes).

Normalized Tables (10 + `schema_migrations`):
    1. companies             (+ sector bucket, F&O, ASM/GSM/T2T surveillance, event-risk dates)
    2. fundamentals          (+ latest_quarter_date, net_debt_to_ebitda, lender GNPA/NNPA/NIM/CASA/CAR, primary/secondary vendor provenance)
    3. ohlcv_daily           (incremental loading via `max_ohlcv_dates()`)
    4. technical_indicators  (+ intraday PDH/PDL/gap/range metrics)
    5. news_catalysts
    6. data_quality_audit    (Gate A: Step 1 & Step 2 + fundamental freshness + pledge status)
    7. chart_analyses        (Phase 3.5: interval + fallback disclosure + candle lag minutes)
    8. analysis_rankings     (Phase 4: raw & confidence-shrunk scores, sector-cap status)
    9. horizon_rankings      (Phase 4: Intraday/Swing/Long-Term + gross/net after-cost R:R + sizing)
   10. signal_outcomes       (Forward-tracking: 1D/5D/20D returns vs Nifty, SL/Target hit, R-multiple)
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 6

try:
    from sqlalchemy import (
        Boolean,
        Column,
        Float,
        ForeignKey,
        Index,
        Integer,
        String,
        Text,
        UniqueConstraint,
        create_engine,
        event,
        text,
    )
    from sqlalchemy.dialects.postgresql import insert as pg_insert
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert
    from sqlalchemy.orm import DeclarativeBase, Session

    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _chunks(seq: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for i in range(0, len(seq), max(1, size)):
        yield seq[i : i + max(1, size)]


def _sanitize_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, float) and (val != val):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(val, "item") and callable(val.item):
        return val.item()
    return val


_CONFLICT_KEYS: dict[str, tuple[str, ...]] = {
    "companies": ("ticker",),
    "fundamentals": ("ticker", "fetch_date"),
    "ohlcv_daily": ("ticker", "date"),
    "technical_indicators": ("ticker", "calc_date"),
    "news_catalysts": ("ticker", "date", "headline"),
    "data_quality_audit": ("run_date", "ticker"),
    "chart_analyses": ("run_date", "ticker"),
    "analysis_rankings": ("run_date", "ticker"),
    "horizon_rankings": ("run_date", "horizon", "ticker"),
    "signal_outcomes": ("signal_date", "horizon", "ticker"),
    "model_runs": ("run_id",),
}

_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        description TEXT NOT NULL,
        applied_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS companies (
        ticker TEXT PRIMARY KEY,
        company_name TEXT NOT NULL,
        isin TEXT,
        bse_code TEXT,
        sector TEXT,
        industry TEXT,
        fin_type TEXT NOT NULL DEFAULT 'NON_FIN',
        is_lender_bfsi INTEGER NOT NULL DEFAULT 0,
        is_capital_intensive INTEGER NOT NULL DEFAULT 0,
        is_asset_light INTEGER NOT NULL DEFAULT 0,
        is_cyclical INTEGER NOT NULL DEFAULT 0,
        market_cap_cr REAL,
        amfi_rank INTEGER,
        market_cap_category TEXT,
        is_fno_eligible INTEGER,
        in_fno_ban INTEGER NOT NULL DEFAULT 0,
        surveillance_flag TEXT NOT NULL DEFAULT 'NONE',
        price_band_pct REAL,
        next_earnings_date TEXT,
        ex_corp_action_date TEXT,
        corp_action_note TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fundamentals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        fetch_date TEXT NOT NULL,
        basis TEXT,
        latest_quarter_label TEXT,
        latest_quarter_date TEXT,
        cmp REAL,
        primary_price_source TEXT,
        book_value REAL,
        eps REAL,
        pe_ratio REAL,
        industry_pe REAL,
        median_pe_5y REAL,
        pb_ratio REAL,
        peg_ratio REAL,
        ev_ebitda REAL,
        roe REAL,
        roce REAL,
        debt_to_equity REAL,
        net_debt_to_ebitda REAL,
        interest_coverage REAL,
        revenue_cagr_3y REAL,
        revenue_cagr_5y REAL,
        profit_cagr_3y REAL,
        profit_cagr_5y REAL,
        qtr_sales_yoy_pct REAL,
        qtr_profit_yoy_pct REAL,
        opm_pct REAL,
        npm_pct REAL,
        operating_cash_flow REAL,
        free_cash_flow REAL,
        dividend_yield REAL,
        promoter_holding_pct REAL,
        promoter_pledge_pct REAL,
        fii_dii_holding_pct REAL,
        public_holding_pct REAL,
        gnpa_pct REAL,
        nnpa_pct REAL,
        nim_pct REAL,
        casa_pct REAL,
        car_pct REAL,
        secondary_cmp REAL,
        secondary_mcap_cr REAL,
        secondary_pe REAL,
        secondary_roe REAL,
        secondary_debt_to_equity REAL,
        secondary_source TEXT,
        source TEXT,
        updated_at TEXT NOT NULL,
        UNIQUE(ticker, fetch_date)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_fundamentals_ticker ON fundamentals(ticker)",
    """
    CREATE TABLE IF NOT EXISTS ohlcv_daily (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        date TEXT NOT NULL,
        open REAL NOT NULL,
        high REAL NOT NULL,
        low REAL NOT NULL,
        close REAL NOT NULL,
        volume REAL NOT NULL,
        nse_close REAL,
        nse_volume REAL,
        delivery_qty REAL,
        delivery_pct REAL,
        source TEXT,
        updated_at TEXT NOT NULL,
        UNIQUE(ticker, date)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_ohlcv_ticker_date ON ohlcv_daily(ticker, date)",
    """
    CREATE TABLE IF NOT EXISTS technical_indicators (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        calc_date TEXT NOT NULL,
        cmp REAL,
        prev_day_high REAL,
        prev_day_low REAL,
        prev_day_close REAL,
        gap_pct REAL,
        intraday_range_14d_pct REAL,
        sma_20 REAL,
        sma_50 REAL,
        sma_200 REAL,
        ema_20 REAL,
        ema_50 REAL,
        rsi_14 REAL,
        macd REAL,
        macd_signal REAL,
        macd_hist REAL,
        bb_upper REAL,
        bb_middle REAL,
        bb_lower REAL,
        bb_width_pct REAL,
        atr_14 REAL,
        atr_pct REAL,
        avg_volume_20d REAL,
        avg_turnover_cr REAL,
        current_volume REAL,
        volume_ratio REAL,
        delivery_pct REAL,
        relative_strength_vs_nifty REAL,
        high_52w REAL,
        low_52w REAL,
        pct_from_52w_high REAL,
        support_level REAL,
        resistance_level REAL,
        pivot_point REAL,
        trend_signal TEXT,
        golden_death_cross TEXT,
        bb_status TEXT,
        yang_zhang_vol_pct REAL,
        corwin_schultz_bps REAL,
        amihud_illiq REAL,
        kyles_lambda REAL,
        ofi_proxy REAL,
        ou_half_life_days REAL,
        ou_zscore REAL,
        updated_at TEXT NOT NULL,
        UNIQUE(ticker, calc_date)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS news_catalysts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        date TEXT NOT NULL,
        headline TEXT NOT NULL,
        url TEXT,
        source TEXT,
        sentiment_tag TEXT,
        sentiment_score REAL,
        updated_at TEXT NOT NULL,
        UNIQUE(ticker, date, headline)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS data_quality_audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_date TEXT NOT NULL,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        step1_status TEXT NOT NULL,
        step2_status TEXT NOT NULL,
        overall_status TEXT NOT NULL,
        confidence_score REAL NOT NULL,
        field_completeness_pct REAL NOT NULL,
        expected_session_date TEXT,
        latest_price_date TEXT,
        sessions_behind INTEGER,
        freshness_status TEXT,
        fundamental_age_days INTEGER,
        pledge_status TEXT NOT NULL DEFAULT 'UNKNOWN',
        independent_price_check INTEGER NOT NULL DEFAULT 0,
        price_drift_pct REAL,
        volume_drift_pct REAL,
        issues_json TEXT NOT NULL DEFAULT '[]',
        warnings_json TEXT NOT NULL DEFAULT '[]',
        updated_at TEXT NOT NULL,
        UNIQUE(run_date, ticker)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chart_analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_date TEXT NOT NULL,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        prelim_rank INTEGER NOT NULL,
        bar_interval TEXT NOT NULL DEFAULT '15m',
        is_intraday_fallback INTEGER NOT NULL DEFAULT 0,
        candle_lag_minutes REAL,
        market_is_live INTEGER NOT NULL DEFAULT 0,
        session_label TEXT NOT NULL,
        timestamp_ist TEXT NOT NULL,
        timeframe_alignment TEXT NOT NULL,
        vwap_label TEXT NOT NULL DEFAULT 'VWAP',
        vwap_position TEXT NOT NULL,
        orb_status TEXT NOT NULL,
        candle_pattern TEXT NOT NULL,
        rsi_intraday REAL,
        volume_confirmation TEXT NOT NULL,
        verdict TEXT NOT NULL,
        confidence_adj REAL NOT NULL DEFAULT 0.0,
        applied_to_score INTEGER NOT NULL DEFAULT 0,
        summary_text TEXT NOT NULL,
        llm_commentary TEXT,
        chart_image_path TEXT,
        updated_at TEXT NOT NULL,
        UNIQUE(run_date, ticker)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS analysis_rankings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_date TEXT NOT NULL,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        is_disqualified INTEGER NOT NULL DEFAULT 0,
        disqualify_reason TEXT,
        event_risk_flag TEXT,
        pledge_status TEXT,
        data_confidence REAL,
        field_completeness_pct REAL,
        shrink_factor REAL,
        raw_fundamental_score REAL,
        raw_valuation_score REAL,
        raw_technical_score REAL,
        fundamental_score REAL,
        valuation_score REAL,
        technical_score REAL,
        chart_adj REAL NOT NULL DEFAULT 0.0,
        composite_score REAL,
        factor_zscore REAL,
        expected_alpha_pct REAL,
        valuation_status TEXT,
        valuation_justification TEXT,
        earnings_yield_pct REAL,
        graham_number REAL,
        sector_capped INTEGER NOT NULL DEFAULT 0,
        final_rank INTEGER,
        diversified_rank INTEGER,
        sector_rank INTEGER,
        sector_peer_count INTEGER,
        trade_bias TEXT,
        stop_loss_ref REAL,
        target_ref REAL,
        net_risk_reward REAL,
        updated_at TEXT NOT NULL,
        UNIQUE(run_date, ticker)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS horizon_rankings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_date TEXT NOT NULL,
        horizon TEXT NOT NULL,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        score REAL NOT NULL,
        rank INTEGER NOT NULL,
        signal TEXT NOT NULL,
        list_bucket TEXT NOT NULL,
        session_timing TEXT,
        fno_note TEXT,
        event_risk_flag TEXT,
        entry_ref REAL,
        stop_loss_ref REAL,
        target_ref REAL,
        gross_risk_reward REAL,
        est_cost_pct REAL,
        net_risk_reward REAL,
        qty_per_1l INTEGER,
        short_note TEXT,
        rationale TEXT,
        updated_at TEXT NOT NULL,
        UNIQUE(run_date, horizon, ticker)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS signal_outcomes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        signal_date TEXT NOT NULL,
        horizon TEXT NOT NULL,
        ticker TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
        signal TEXT NOT NULL,
        entry_price REAL NOT NULL,
        stop_loss_ref REAL,
        target_ref REAL,
        ret_1d_pct REAL,
        ret_5d_pct REAL,
        ret_20d_pct REAL,
        nifty_ret_5d_pct REAL,
        nifty_ret_20d_pct REAL,
        alpha_5d_pct REAL,
        alpha_20d_pct REAL,
        barrier_outcome TEXT NOT NULL DEFAULT 'OPEN',
        days_to_outcome INTEGER,
        est_cost_pct REAL,
        universe_eqw_ret_20d_pct REAL,
        gap_fill_note TEXT,
        split_adj_factor REAL,
        actual_entry_price REAL,
        realized_r_mult REAL,
        evaluated_as_of TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(signal_date, horizon, ticker)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_outcomes_horizon_date ON signal_outcomes(horizon, signal_date)",
    """
    CREATE TABLE IF NOT EXISTS model_runs (
        run_id TEXT PRIMARY KEY,
        run_date TEXT NOT NULL,
        model_version TEXT NOT NULL,
        mode TEXT NOT NULL,
        params_json TEXT NOT NULL,
        universe_count INTEGER NOT NULL,
        active_count INTEGER NOT NULL,
        gate_b_status TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
)

_BOOL_COLS = frozenset({
    "is_lender_bfsi",
    "is_capital_intensive",
    "is_asset_light",
    "is_cyclical",
    "is_fno_eligible",
    "in_fno_ban",
    "independent_price_check",
    "is_intraday_fallback",
    "market_is_live",
    "applied_to_score",
    "is_disqualified",
    "sector_capped",
})


class DatabaseManager:
    """Single-DDL relational manager using SQLAlchemy 2.0 (or minimal offline sqlite3 shim)."""

    def __init__(self, db_url: str, echo: bool = False, bulk_chunk_size: int = 500) -> None:
        self.db_url = db_url
        self.echo = echo
        self.bulk_chunk_size = bulk_chunk_size
        self.backend = "sqlalchemy" if HAS_SQLALCHEMY else "sqlite3_compat"
        self._engine: Any = None
        self._conn: sqlite3.Connection | None = None
        self._table_cols_cache: dict[str, set[str]] = {}

        if db_url.startswith("sqlite:///") and not db_url.endswith(":memory:"):
            Path(db_url[len("sqlite:///") :]).parent.mkdir(parents=True, exist_ok=True)

        if HAS_SQLALCHEMY:
            self._engine = create_engine(db_url, echo=echo, future=True)
            if db_url.startswith("sqlite"):

                @event.listens_for(self._engine, "connect")
                def _fk_on(dbapi_conn: Any, _: Any) -> None:
                    c = dbapi_conn.cursor()
                    c.execute("PRAGMA foreign_keys=ON")
                    c.close()

            self._init_schema_sqlalchemy()
        else:
            if not db_url.startswith("sqlite:///") and db_url != "sqlite:///:memory:":
                raise RuntimeError("PostgreSQL URLs require SQLAlchemy (`pip install -r requirements.txt`).")
            path = ":memory:" if db_url == "sqlite:///:memory:" else db_url[len("sqlite:///") :]
            self._conn = sqlite3.connect(path, check_same_thread=False)
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._init_schema_sqlite()

        logger.info("Database ready (%s | schema v%d)", self.backend, SCHEMA_VERSION)

    def _init_schema_sqlalchemy(self) -> None:
        dialect = self._engine.dialect.name
        with self._engine.begin() as conn:
            for raw_ddl in _DDL_STATEMENTS:
                ddl = raw_ddl.strip()
                if dialect == "postgresql":
                    ddl = ddl.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
                    ddl = ddl.replace("REAL", "DOUBLE PRECISION")
                conn.execute(text(ddl))
            from sqlalchemy import inspect as sa_inspect
            insp = sa_inspect(conn)
            fp_type = "DOUBLE PRECISION" if dialect == "postgresql" else "REAL"
            for tbl, col, ctype in (
                ("fundamentals", "median_pe_5y", fp_type),
                ("horizon_rankings", "session_timing", "TEXT"),
                ("signal_outcomes", "est_cost_pct", fp_type),
                ("signal_outcomes", "universe_eqw_ret_20d_pct", fp_type),
                ("signal_outcomes", "gap_fill_note", "TEXT"),
                ("signal_outcomes", "split_adj_factor", fp_type),
                ("signal_outcomes", "actual_entry_price", fp_type),
                ("analysis_rankings", "sector_rank", "INTEGER"),
                ("analysis_rankings", "sector_peer_count", "INTEGER"),
                ("analysis_rankings", "factor_zscore", fp_type),
                ("analysis_rankings", "expected_alpha_pct", fp_type),
                ("technical_indicators", "yang_zhang_vol_pct", fp_type),
                ("technical_indicators", "corwin_schultz_bps", fp_type),
                ("technical_indicators", "amihud_illiq", fp_type),
                ("technical_indicators", "kyles_lambda", fp_type),
                ("technical_indicators", "ofi_proxy", fp_type),
                ("technical_indicators", "ou_half_life_days", fp_type),
                ("technical_indicators", "ou_zscore", fp_type),
            ):
                existing = {c["name"] for c in insp.get_columns(tbl)}
                if col not in existing:
                    conn.execute(text(f"ALTER TABLE {tbl} ADD COLUMN {col} {ctype}"))
            conn.execute(
                text(
                    "INSERT INTO schema_migrations (version, description, applied_at) "
                    "VALUES (:v, :d, :t) ON CONFLICT(version) DO NOTHING"
                ),
                {"v": SCHEMA_VERSION, "d": "v2.1 median_pe_5y, session_timing, net-cost outcome cols", "t": utc_now_iso()},
            )

    def _init_schema_sqlite(self) -> None:
        assert self._conn is not None
        cur = self._conn.cursor()
        for raw_ddl in _DDL_STATEMENTS:
            cur.execute(raw_ddl.strip())
        self._apply_additive_migrations_sqlite(cur)
        cur.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
            (SCHEMA_VERSION, "v2.1 median_pe_5y, session_timing, net-cost outcome cols", utc_now_iso()),
        )
        self._conn.commit()

    @staticmethod
    def _apply_additive_migrations_sqlite(cur: sqlite3.Cursor) -> None:
        additions = (
            ("fundamentals", "median_pe_5y", "REAL"),
            ("horizon_rankings", "session_timing", "TEXT"),
            ("signal_outcomes", "est_cost_pct", "REAL"),
            ("signal_outcomes", "universe_eqw_ret_20d_pct", "REAL"),
            ("signal_outcomes", "gap_fill_note", "TEXT"),
            ("signal_outcomes", "split_adj_factor", "REAL"),
            ("signal_outcomes", "actual_entry_price", "REAL"),
            ("analysis_rankings", "sector_rank", "INTEGER"),
            ("analysis_rankings", "sector_peer_count", "INTEGER"),
            ("analysis_rankings", "factor_zscore", "REAL"),
            ("analysis_rankings", "expected_alpha_pct", "REAL"),
            ("technical_indicators", "yang_zhang_vol_pct", "REAL"),
            ("technical_indicators", "corwin_schultz_bps", "REAL"),
            ("technical_indicators", "amihud_illiq", "REAL"),
            ("technical_indicators", "kyles_lambda", "REAL"),
            ("technical_indicators", "ofi_proxy", "REAL"),
            ("technical_indicators", "ou_half_life_days", "REAL"),
            ("technical_indicators", "ou_zscore", "REAL"),
        )
        for tbl, col, ctype in additions:
            cols = {r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if col not in cols:
                cur.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {ctype}")

    def _valid_columns(self, table_name: str) -> set[str]:
        if table_name in self._table_cols_cache:
            return self._table_cols_cache[table_name]
        if self._engine is not None:
            from sqlalchemy import inspect

            cols = {c["name"] for c in inspect(self._engine).get_columns(table_name)}
        else:
            assert self._conn is not None
            cols = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
        self._table_cols_cache[table_name] = cols
        return cols

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
        if self._conn is not None:
            self._conn.close()

    def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        if self._engine is not None:
            with self._engine.begin() as conn:
                conn.execute(text(sql), params or {})
        else:
            assert self._conn is not None
            self._conn.execute(sql, params or {})
            self._conn.commit()

    def clear_run_tables(self, run_date: str) -> None:
        for tbl in ("data_quality_audit", "chart_analyses", "analysis_rankings", "horizon_rankings"):
            self.execute(f"DELETE FROM {tbl} WHERE run_date = :run_date", {"run_date": run_date})

    def upsert_many(self, table_name: str, rows: list[dict[str, Any]]) -> int:
        """Bulk chunked `ON CONFLICT DO UPDATE` upsert (avoids row-by-row overhead)."""
        if not rows:
            return 0
        valid_cols = self._valid_columns(table_name)
        conflict_cols = _CONFLICT_KEYS[table_name]
        now = utc_now_iso()

        # Union of keys present in this batch intersected with valid table columns
        batch_keys: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k in valid_cols and k != "id" and k not in seen:
                    seen.add(k)
                    batch_keys.append(k)
        if "updated_at" in valid_cols and "updated_at" not in seen:
            batch_keys.append("updated_at")

        normalized: list[dict[str, Any]] = []
        for r in rows:
            item: dict[str, Any] = {}
            for k in batch_keys:
                v = _sanitize_value(r.get(k))
                if k == "updated_at" and v is None:
                    v = now
                elif k in _BOOL_COLS and isinstance(v, bool):
                    v = int(v)
                item[k] = v
            normalized.append(item)

        col_list = ", ".join(batch_keys)
        placeholders = ", ".join(f":{k}" for k in batch_keys)
        conflict_list = ", ".join(conflict_cols)
        updates = [f"{k} = excluded.{k}" for k in batch_keys if k not in conflict_cols]
        if updates:
            sql = (
                f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders}) "
                f"ON CONFLICT({conflict_list}) DO UPDATE SET {', '.join(updates)}"
            )
        else:
            sql = (
                f"INSERT INTO {table_name} ({col_list}) VALUES ({placeholders}) "
                f"ON CONFLICT({conflict_list}) DO NOTHING"
            )

        if self._engine is not None:
            stmt = text(sql)
            with self._engine.begin() as conn:
                for chunk in _chunks(normalized, self.bulk_chunk_size):
                    conn.execute(stmt, chunk)
        else:
            assert self._conn is not None
            cur = self._conn.cursor()
            for chunk in _chunks(normalized, self.bulk_chunk_size):
                cur.executemany(sql, chunk)
            self._conn.commit()
        return len(normalized)

    def query_df(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        if self._engine is not None:
            with self._engine.connect() as conn:
                return pd.read_sql_query(text(sql), conn, params=params or {})
        assert self._conn is not None
        return pd.read_sql_query(sql, self._conn, params=params or {})

    def max_ohlcv_dates(self, tickers: list[str] | None = None) -> dict[str, str]:
        """Return `{ticker: latest_stored_iso_date}` for incremental OHLCV loading."""
        if tickers is not None and len(tickers) == 0:
            return {}
        if tickers:
            p_map = {f"t{i}": t for i, t in enumerate(tickers)}
            ph = ", ".join(f":{k}" for k in p_map)
            df = self.query_df(
                f"SELECT ticker, MAX(date) AS max_dt FROM ohlcv_daily WHERE ticker IN ({ph}) GROUP BY ticker",
                p_map,
            )
        else:
            df = self.query_df("SELECT ticker, MAX(date) AS max_dt FROM ohlcv_daily GROUP BY ticker")
        return {str(r["ticker"]): str(r["max_dt"]) for r in df.to_dict(orient="records")} if not df.empty else {}

    def fetch_latest_fundamentals(
        self,
        *,
        tickers: list[str] | None = None,
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """Return latest fundamental snapshot strictly scoped to `tickers` and `<= as_of_date`."""
        if tickers is not None and len(tickers) == 0:
            return pd.DataFrame()
        params: dict[str, Any] = {}
        where_sub = []
        where_outer = []

        if as_of_date:
            where_sub.append("fetch_date <= :as_of_dt")
            params["as_of_dt"] = as_of_date
        if tickers is not None:
            t_keys = []
            for i, t in enumerate(tickers):
                k = f"t{i}"
                params[k] = t
                t_keys.append(f":{k}")
            in_clause = f"ticker IN ({', '.join(t_keys)})"
            where_sub.append(in_clause)
            where_outer.append(f"c.{in_clause}")

        sub_sql = f"WHERE {' AND '.join(where_sub)}" if where_sub else ""
        outer_sql = f"WHERE {' AND '.join(where_outer)}" if where_outer else ""
        sql = f"""
        SELECT c.company_name, c.isin, c.bse_code, c.sector, c.industry,
               c.fin_type, c.is_lender_bfsi, c.is_capital_intensive, c.is_asset_light, c.is_cyclical,
               c.market_cap_cr, c.amfi_rank, c.market_cap_category,
               c.is_fno_eligible, c.in_fno_ban, c.surveillance_flag, c.price_band_pct,
               c.next_earnings_date, c.ex_corp_action_date, c.corp_action_note,
               f.*
        FROM companies c
        JOIN fundamentals f ON f.ticker = c.ticker
        JOIN (
            SELECT ticker, MAX(fetch_date) AS max_dt
            FROM fundamentals
            {sub_sql}
            GROUP BY ticker
        ) latest ON latest.ticker = f.ticker AND latest.max_dt = f.fetch_date
        {outer_sql}
        ORDER BY c.ticker
        """
        return self.query_df(sql, params)

    def fetch_ohlcv(self, ticker: str, *, as_of_date: str | None = None) -> pd.DataFrame:
        """Return chronological daily OHLCV strictly `<= as_of_date` when provided."""
        if as_of_date:
            sql = """
            SELECT date, open, high, low, close, volume, nse_close, nse_volume,
                   delivery_qty, delivery_pct, source
            FROM ohlcv_daily
            WHERE ticker = :ticker AND date <= :as_of_date
            ORDER BY date ASC
            """
            return self.query_df(sql, {"ticker": ticker, "as_of_date": as_of_date})
        sql = """
        SELECT date, open, high, low, close, volume, nse_close, nse_volume,
               delivery_qty, delivery_pct, source
        FROM ohlcv_daily
        WHERE ticker = :ticker
        ORDER BY date ASC
        """
        return self.query_df(sql, {"ticker": ticker})

    def fetch_table(
        self,
        table_name: str,
        where_date_col: str | None = None,
        dt: str | None = None,
        tickers: list[str] | None = None,
    ) -> pd.DataFrame:
        if tickers is not None and len(tickers) == 0:
            return pd.DataFrame()
        clauses: list[str] = []
        params: dict[str, Any] = {}
        if where_date_col and dt:
            clauses.append(f"{where_date_col} = :dt")
            params["dt"] = dt
        if tickers is not None:
            t_keys = []
            for i, t in enumerate(tickers):
                k = f"t{i}"
                params[k] = t
                t_keys.append(f":{k}")
            clauses.append(f"ticker IN ({', '.join(t_keys)})")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self.query_df(f"SELECT * FROM {table_name} {where_sql}", params)

    def delete_ohlcv_for_ticker(self, ticker: str) -> None:
        """Remove stored daily OHLCV for `ticker` prior to a full re-pull after a split/bonus seam."""
        self.execute("DELETE FROM ohlcv_daily WHERE ticker = :ticker", {"ticker": ticker})

    def has_fundamentals_on_or_before(self, as_of_date: str, tickers: list[str] | None = None) -> int:
        """Count distinct tickers that already have stored fundamental snapshots with fetch_date <= as_of_date."""
        df = self.fetch_latest_fundamentals(tickers=tickers, as_of_date=as_of_date)
        return int(df["ticker"].nunique()) if not df.empty else 0

    def backup_sqlite(self, dest_path: Path) -> Path:
        """Create an atomic online backup of a SQLite database file."""
        if not self.db_url.startswith("sqlite:///") or self.db_url.endswith(":memory:"):
            raise RuntimeError("SQLite backup only applies to file-backed SQLite databases.")
        src_path = Path(self.db_url[len("sqlite:///") :])
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        src_conn = sqlite3.connect(str(src_path))
        dst_conn = sqlite3.connect(str(dest_path))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        logger.info("SQLite atomic backup saved to %s", dest_path)
        return dest_path

    def replace_ohlcv_for_ticker(self, ticker: str, rows: list[dict[str, Any]]) -> int:
        """Atomically replace a ticker's OHLCV history ONLY when `rows` is non-empty.

        Prevents wiping out stored price history if a split/bonus re-pull fails upstream.
        """
        if not rows:
            logger.warning("Refusing to replace OHLCV for %s with empty replacement set.", ticker)
            return 0
        self.delete_ohlcv_for_ticker(ticker)
        return self.upsert_many("ohlcv_daily", rows)

    def rescale_historical_signals(self, ticker: str, up_to_date: str, factor: float) -> int:
        """Rescale stored `horizon_rankings` price levels after a split/bonus adjustment seam."""
        if factor <= 0 or abs(factor - 1.0) <= 1e-6:
            return 0
        existing = self.query_df(
            "SELECT COUNT(*) AS n FROM horizon_rankings WHERE ticker = :t AND run_date <= :d AND entry_ref IS NOT NULL",
            {"t": ticker, "d": up_to_date},
        )
        n = int(existing["n"].iloc[0]) if not existing.empty else 0
        if n == 0:
            return 0
        self.execute(
            """
            UPDATE horizon_rankings
            SET entry_ref = CASE WHEN entry_ref IS NOT NULL THEN ROUND(entry_ref * :f, 4) ELSE NULL END,
                stop_loss_ref = CASE WHEN stop_loss_ref IS NOT NULL THEN ROUND(stop_loss_ref * :f, 4) ELSE NULL END,
                target_ref = CASE WHEN target_ref IS NOT NULL THEN ROUND(target_ref * :f, 4) ELSE NULL END
            WHERE ticker = :t AND run_date <= :d
            """,
            {"f": float(factor), "t": ticker, "d": up_to_date},
        )
        logger.info("Rescaled %d historical horizon signal(s) for %s by factor %.6f (<= %s).", n, ticker, factor, up_to_date)
        return n
