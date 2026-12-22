"""NSE India archive client for official Bhavcopy delivery data & index constituents.

Uses public `nsearchives.nseindia.com` static CSV archives (no login or session cookies
required) rather than session-gated `/api/` endpoints disallowed by NSE robots.txt.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import pandas as pd

from config import (
    DEFAULT_NIFTY50_CSV,
    NSE_FNO_MKTLOTS_URL,
    NSE_FNO_SECBAN_DATED_URL,
    NSE_FNO_SECBAN_LATEST_URL,
    NSE_INDEX_CSV_URLS,
)
from nse_calendar import is_nse_trading_day, today_ist
from .http_client import PoliteHttpClient
from .normalize import clean_float, normalize_ticker

logger = logging.getLogger(__name__)


class NSEBhavcopyClient:
    """Downloads NSE full EOD Bhavcopy CSVs (OHLCV + Delivery %) and index symbol lists."""

    BHAVCOPY_URL = (
        "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
    )

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http

    def load_index_universe(
        self,
        universe: str = "nifty50",
        watchlist_csv: Path | None = None,
    ) -> pd.DataFrame:
        """Load ticker universe from custom CSV, live NSE archive CSV, or bundled fallback."""
        if watchlist_csv is not None:
            df = pd.read_csv(watchlist_csv)
            return self._standardize_universe_df(df)

        key = universe.strip().lower()
        url = NSE_INDEX_CSV_URLS.get(key)
        if url:
            csv_text = self.http.get_text(
                url,
                delay_range=self.http.cfg.nse_delay_range,
                ttl_hours=24.0,
                check_robots=False,
                allow_404=True,
            )
            if csv_text and "Symbol" in csv_text:
                try:
                    df = pd.read_csv(StringIO(csv_text))
                    logger.info("Loaded %d symbols from NSE %s archive CSV", len(df), key)
                    return self._standardize_universe_df(df)
                except Exception as exc:
                    logger.warning("Failed parsing NSE %s CSV: %s", key, exc)

        logger.info("Using bundled offline fallback watchlist: %s", DEFAULT_NIFTY50_CSV.name)
        df = pd.read_csv(DEFAULT_NIFTY50_CSV)
        return self._standardize_universe_df(df)

    @staticmethod
    def _standardize_universe_df(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        sym_col = next(
            (c for c in ("symbol", "ticker", "nse_symbol", "stock") if c in df.columns),
            None,
        )
        if sym_col is None:
            raise ValueError(
                f"Watchlist CSV must contain a 'symbol' or 'ticker' column; found {list(df.columns)}"
            )
        out = pd.DataFrame()
        out["symbol"] = df[sym_col].astype(str).map(normalize_ticker)
        out["company_name"] = df.get("company_name", out["symbol"])
        out["sector"] = df.get("industry", df.get("sector", pd.Series([None] * len(df))))
        out["isin"] = df.get("isin_code", df.get("isin", pd.Series([None] * len(df))))
        out["bse_code"] = (
            df["bse_code"].astype(str).str.replace(r"\.0$", "", regex=True)
            if "bse_code" in df.columns
            else None
        )
        out["is_fno_eligible"] = pd.to_numeric(df["is_fno_eligible"], errors="coerce") if "is_fno_eligible" in df.columns else None
        out["amfi_rank"] = (
            pd.to_numeric(df["amfi_rank"], errors="coerce")
            if "amfi_rank" in df.columns
            else None
        )
        out = out[out["symbol"].str.len() > 0].drop_duplicates(subset=["symbol"]).reset_index(drop=True)
        return out

    def fetch_recent_bhavcopies(
        self,
        trading_days: int = 5,
        as_of: date | None = None,
    ) -> pd.DataFrame:
        """Download up to `trading_days` recent NSE full Bhavcopy CSVs (EQ series only)."""
        ref_date = as_of or today_ist()
        frames: list[pd.DataFrame] = []
        cursor = ref_date
        checked = 0
        max_calendar_lookback = max(trading_days * 3, self.http.cfg.bhavcopy_lookback_days)

        while len(frames) < trading_days and checked < max_calendar_lookback:
            if is_nse_trading_day(cursor):  # Skip weekends AND official NSE public holidays
                df_day = self._fetch_single_day(cursor)
                if df_day is not None and not df_day.empty:
                    frames.append(df_day)
            cursor -= timedelta(days=1)
            checked += 1

        if not frames:
            logger.warning("No NSE Bhavcopy files retrieved in last %d calendar days", checked)
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        logger.info(
            "Fetched %d NSE Bhavcopy trading days (%d EQ rows total)",
            len(frames),
            len(combined),
        )
        return combined

    def _fetch_single_day(self, day: date) -> pd.DataFrame | None:
        ddmmyyyy = day.strftime("%d%m%Y")
        url = self.BHAVCOPY_URL.format(ddmmyyyy=ddmmyyyy)
        raw_text = self.http.get_text(
            url,
            delay_range=self.http.cfg.nse_delay_range,
            ttl_hours=72.0,
            check_robots=False,
            allow_404=True,
        )
        if not raw_text or len(raw_text) < 2000 or "SYMBOL" not in raw_text:
            return None

        try:
            df = pd.read_csv(StringIO(raw_text))
            df.columns = [str(c).strip().upper() for c in df.columns]
            if "SERIES" in df.columns:
                df["SERIES"] = df["SERIES"].astype(str).str.strip().str.upper()
                df = df[df["SERIES"] == "EQ"].copy()

            parsed = pd.DataFrame()
            parsed["ticker"] = df["SYMBOL"].astype(str).str.strip().str.upper()
            parsed["date"] = day.isoformat()
            parsed["nse_open"] = df.get("OPEN_PRICE", pd.Series(dtype=float)).map(clean_float)
            parsed["nse_high"] = df.get("HIGH_PRICE", pd.Series(dtype=float)).map(clean_float)
            parsed["nse_low"] = df.get("LOW_PRICE", pd.Series(dtype=float)).map(clean_float)
            parsed["nse_close"] = df.get("CLOSE_PRICE", pd.Series(dtype=float)).map(clean_float)
            parsed["nse_volume"] = df.get("TTL_TRD_QNTY", pd.Series(dtype=float)).map(clean_float)
            parsed["delivery_qty"] = df.get("DELIV_QTY", pd.Series(dtype=float)).map(clean_float)
            parsed["delivery_pct"] = df.get("DELIV_PER", pd.Series(dtype=float)).map(clean_float)
            return parsed.dropna(subset=["ticker", "nse_close"]).reset_index(drop=True)
        except Exception as exc:
            logger.warning("Could not parse Bhavcopy for %s: %s", day.isoformat(), exc)
            return None

    def fetch_fno_lot_sizes(self) -> dict[str, int] | None:
        """Auto-fetch live NSE F&O permitted symbols AND current lot sizes from `fo_mktlots.csv`."""
        raw = self.http.get_text(
            NSE_FNO_MKTLOTS_URL,
            delay_range=self.http.cfg.nse_delay_range,
            ttl_hours=24.0,
            check_robots=False,
            allow_404=True,
        )
        if not raw or "SYMBOL" not in raw.upper():
            return None
        try:
            lot_map: dict[str, int] = {}
            for line in raw.splitlines():
                parts = [c.strip() for c in line.split(",")]
                if len(parts) < 2:
                    continue
                cand = parts[1].upper()
                if not cand or cand in ("SYMBOL", "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"):
                    continue
                if "UNDERLYING" in parts[0].upper() or "DERIVATIVES" in parts[0].upper():
                    continue
                lot_val = 0
                for tok in parts[2:]:
                    f = clean_float(tok)
                    if f is not None and f >= 1:
                        lot_val = int(round(f))
                        break
                lot_map[normalize_ticker(cand)] = lot_val
            if lot_map:
                logger.info("Auto-loaded %d F&O symbols & lot sizes from live NSE fo_mktlots.csv", len(lot_map))
                return lot_map
        except Exception as exc:
            logger.warning("Could not parse NSE fo_mktlots.csv: %s", exc)
        return None

    def fetch_fno_eligible_symbols(self) -> set[str] | None:
        """Auto-fetch live NSE F&O permitted symbol list (`fo_mktlots.csv`). Returns None on failure."""
        lots = self.fetch_fno_lot_sizes()
        return set(lots.keys()) if lots is not None else None

    def fetch_fno_ban_list(self, as_of: date | None = None) -> set[str] | None:
        """Auto-fetch daily NSE F&O ban list (`fo_secban.csv`). Returns None if unavailable, set() if empty."""
        urls = [NSE_FNO_SECBAN_LATEST_URL]
        if as_of is not None:
            urls.insert(0, NSE_FNO_SECBAN_DATED_URL.format(ddmmyyyy=as_of.strftime("%d%m%Y")))
        for url in urls:
            raw = self.http.get_text(
                url,
                delay_range=self.http.cfg.nse_delay_range,
                ttl_hours=2.0,
                check_robots=False,
                allow_404=True,
            )
            if not raw:
                continue
            upper = raw.upper()
            if "SECURITIES IN BAN" not in upper and "NO SECURITIES" not in upper and "," not in raw:
                continue
            banned: set[str] = set()
            for line in raw.splitlines():
                line_s = line.strip()
                if not line_s or "SECURITIES IN BAN" in line_s.upper() or "NIL" == line_s.upper():
                    continue
                parts = [p.strip() for p in line_s.split(",") if p.strip()]
                tok = parts[1] if (len(parts) >= 2 and parts[0].isdigit()) else parts[0]
                tok = normalize_ticker(tok)
                if tok and tok.isalnum() and len(tok) <= 20 and tok != "SYMBOL":
                    banned.add(tok)
            logger.info("Auto-loaded NSE F&O ban list (%d symbol(s) banned)", len(banned))
            return banned
        return None

    @staticmethod
    def parse_reg_ind_surveillance_csv(path: Path) -> dict[str, dict[str, object]]:
        """Parse official NSE `REG_INDDDMMYY.csv` regulatory indicator file (ASM/GSM/Pledge flags)."""
        if not path.exists():
            return {}
        df = pd.read_csv(path)
        cols = {str(c).strip().lower(): c for c in df.columns}
        sym_col = next((v for k, v in cols.items() if "symbol" in k or "scrip" in k), None)
        if not sym_col:
            return {}
        out: dict[str, dict[str, object]] = {}
        for r in df.to_dict(orient="records"):
            sym = normalize_ticker(str(r.get(sym_col) or ""))
            if not sym:
                continue
            flag = "NONE"
            for k, orig in cols.items():
                val = str(r.get(orig) or "").strip()
                if not val or val in ("100", "nan", "None", "NA", "0"):
                    continue
                if "gsm" in k and val in ("1", "2", "3", "4", "6"):
                    flag = "GSM"
                    break
                if "asm" in k and val in ("1", "2", "3", "4"):
                    flag = "ASM_2" if val in ("2", "3", "4") else "ASM_1"
            out[sym] = {"surveillance_flag": flag}
        return out
