"""NSE India trading calendar, 2026/2027 coverage validator, and point-in-time session resolver.

Key fixes in v2.0:
    * IST default date helper (`today_ist()`) so `--run-date` never drifts to server UTC/local time.
    * Supports back-dated `as_of_date` runs for reproducible point-in-time replay.
    * Validates holiday-calendar coverage (`confirmed` / `tentative` / `missing`) and warns
      within 30 days of year-end if next year's official NSE circular is still tentative.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from functools import lru_cache
from pathlib import Path

from config import NSE_HOLIDAYS_JSON

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

NSE_PREOPEN_START = dt_time(9, 0)
NSE_MARKET_OPEN = dt_time(9, 15)
NSE_MARKET_CLOSE = dt_time(15, 30)
NSE_BHAVCOPY_READY = dt_time(19, 0)


def now_ist(now_utc: datetime | None = None) -> datetime:
    """Return timezone-aware current datetime in IST (UTC+05:30)."""
    return (now_utc or datetime.now(timezone.utc)).astimezone(IST)


def today_ist(now_utc: datetime | None = None) -> date:
    """Return today's calendar date in IST (never server local timezone)."""
    return now_ist(now_utc).date()


@dataclass(frozen=True)
class CalendarCoverage:
    year: int
    status: str  # "confirmed" | "tentative" | "missing"
    next_year: int
    next_year_status: str
    warning: str | None


@dataclass(frozen=True)
class MarketSessionInfo:
    """Snapshot of the NSE market state and authoritative expected latest trading session date."""

    timestamp_ist: str
    as_of_date_ist: date
    is_historical_replay: bool
    is_live: bool
    is_preopen: bool
    is_holiday: bool
    holiday_name: str | None
    is_weekend: bool
    session_label: str
    expected_ohlcv_date: date
    expected_bhavcopy_date: date
    resolution_note: str
    calendar_coverage: CalendarCoverage


@lru_cache(maxsize=8)
def load_nse_calendar(
    holidays_file: Path = NSE_HOLIDAYS_JSON,
) -> tuple[dict[date, str], dict[date, str], dict[int, str]]:
    """Load `(holidays_map, special_sessions_map, year_status_map)` from JSON."""
    holidays: dict[date, str] = {}
    specials: dict[date, str] = {}
    year_status: dict[int, str] = {}
    if not holidays_file.exists():
        logger.warning("NSE holidays file missing at %s; using weekday-only fallback.", holidays_file)
        return holidays, specials, year_status
    try:
        payload = json.loads(holidays_file.read_text(encoding="utf-8"))
        for yr_s, st in (payload.get("year_status") or {}).items():
            year_status[int(yr_s)] = str(st).lower()
        for iso_str, desc in (payload.get("holidays") or {}).items():
            d = date.fromisoformat(iso_str)
            holidays[d] = str(desc)
            year_status.setdefault(d.year, "confirmed")
        for iso_str, desc in (payload.get("special_sessions") or {}).items():
            specials[date.fromisoformat(iso_str)] = str(desc)
    except Exception as exc:
        logger.warning("Could not parse NSE holiday file %s: %s", holidays_file, exc)
    return holidays, specials, year_status


def check_calendar_coverage(
    target_date: date,
    holidays_file: Path = NSE_HOLIDAYS_JSON,
    lookahead_days: int = 30,
) -> CalendarCoverage:
    """Verify whether `nse_holidays.json` covers `target_date`'s year (and upcoming year near Dec)."""
    _, _, year_status = load_nse_calendar(holidays_file)
    cur_st = year_status.get(target_date.year, "missing")
    nxt_yr = target_date.year + 1
    nxt_st = year_status.get(nxt_yr, "missing")
    days_to_year_end = (date(target_date.year, 12, 31) - target_date).days

    warn: str | None = None
    if cur_st == "missing":
        warn = (
            f"Holiday calendar has NO entries for {target_date.year}! "
            f"Public holidays will be misread as trading days — update data/nse_holidays.json."
        )
    elif cur_st == "tentative":
        warn = (
            f"Holiday calendar for {target_date.year} is TENTATIVE (pending official NSE circular). "
            f"Verify lunar festival dates once NSE publishes its circular."
        )
    elif days_to_year_end <= lookahead_days and nxt_st != "confirmed":
        warn = (
            f"{nxt_yr} is {days_to_year_end} day(s) away and its holiday calendar is '{nxt_st}' "
            f"— update data/nse_holidays.json once NSE publishes the official {nxt_yr} circular."
        )

    return CalendarCoverage(
        year=target_date.year,
        status=cur_st,
        next_year=nxt_yr,
        next_year_status=nxt_st,
        warning=warn,
    )


def is_nse_trading_day(day: date, holidays_file: Path = NSE_HOLIDAYS_JSON) -> bool:
    holidays, specials, _ = load_nse_calendar(holidays_file)
    if day in specials:
        return True
    if day.weekday() >= 5:
        return False
    return day not in holidays


def get_holiday_name(day: date, holidays_file: Path = NSE_HOLIDAYS_JSON) -> str | None:
    holidays, _, _ = load_nse_calendar(holidays_file)
    return holidays.get(day)


def previous_trading_day(day: date, holidays_file: Path = NSE_HOLIDAYS_JSON) -> date:
    cursor = day - timedelta(days=1)
    for _ in range(25):
        if is_nse_trading_day(cursor, holidays_file):
            return cursor
        cursor -= timedelta(days=1)
    return cursor


def last_trading_day_on_or_before(day: date, holidays_file: Path = NSE_HOLIDAYS_JSON) -> date:
    if is_nse_trading_day(day, holidays_file):
        return day
    return previous_trading_day(day, holidays_file)


def count_trading_sessions_between(
    older: date | str,
    newer: date | str,
    holidays_file: Path = NSE_HOLIDAYS_JSON,
) -> int:
    """Count exact NSE trading sessions strictly after `older` up to and including `newer`."""
    d_old = date.fromisoformat(str(older)[:10]) if isinstance(older, str) else older
    d_new = date.fromisoformat(str(newer)[:10]) if isinstance(newer, str) else newer
    if d_old >= d_new:
        return 0
    sessions = 0
    cur = d_old + timedelta(days=1)
    while cur <= d_new:
        if is_nse_trading_day(cur, holidays_file):
            sessions += 1
        cur += timedelta(days=1)
    return sessions


def recent_trading_dates(
    end_session: date,
    n_bars: int,
    holidays_file: Path = NSE_HOLIDAYS_JSON,
) -> list[date]:
    out: list[date] = []
    cur = last_trading_day_on_or_before(end_session, holidays_file)
    while len(out) < n_bars:
        if is_nse_trading_day(cur, holidays_file):
            out.append(cur)
        cur -= timedelta(days=1)
    out.reverse()
    return out


def resolve_market_session(
    now_utc: datetime | None = None,
    *,
    as_of_date: date | str | None = None,
    holidays_file: Path = NSE_HOLIDAYS_JSON,
    observed_benchmark_date: str | None = None,
    observed_bhavcopy_date: str | None = None,
    lookahead_warn_days: int = 30,
) -> MarketSessionInfo:
    """Resolve NSE market state & expected fresh session date (supports historical replay)."""
    cur_ist = now_ist(now_utc)
    wall_today = cur_ist.date()
    ts_str = cur_ist.strftime("%Y-%m-%d %H:%M IST")

    if as_of_date is not None:
        ref_date = date.fromisoformat(str(as_of_date)[:10]) if isinstance(as_of_date, str) else as_of_date
    else:
        ref_date = wall_today

    coverage = check_calendar_coverage(ref_date, holidays_file, lookahead_days=lookahead_warn_days)
    is_replay = ref_date < wall_today
    holiday_name = get_holiday_name(ref_date, holidays_file)
    _, specials, _ = load_nse_calendar(holidays_file)
    is_special = ref_date in specials
    is_weekend = ref_date.weekday() >= 5 and not is_special
    is_holiday = holiday_name is not None and not is_special

    if is_replay:
        # Back-dated point-in-time run treats ref_date as EOD completed session
        expected_ohlcv = last_trading_day_on_or_before(ref_date, holidays_file)
        expected_bhav = expected_ohlcv
        label = f"Historical Replay (As-Of {ref_date.isoformat()} EOD)"
        note = (
            f"Back-dated run for {ref_date.isoformat()}; OHLCV sliced strictly <= "
            f"{expected_ohlcv.isoformat()} (note: scraped fundamentals reflect latest filing)."
        )
        return MarketSessionInfo(
            timestamp_ist=ts_str,
            as_of_date_ist=ref_date,
            is_historical_replay=True,
            is_live=False,
            is_preopen=False,
            is_holiday=is_holiday,
            holiday_name=holiday_name,
            is_weekend=is_weekend,
            session_label=label,
            expected_ohlcv_date=expected_ohlcv,
            expected_bhavcopy_date=expected_bhav,
            resolution_note=note,
            calendar_coverage=coverage,
        )

    t = cur_ist.time()
    is_live = False
    is_preopen = False

    if is_holiday:
        expected_ohlcv = previous_trading_day(ref_date, holidays_file)
        expected_bhav = expected_ohlcv
        label = f"Market Closed — {holiday_name} (NSE Holiday)"
        note = f"Public holiday ({holiday_name}); anchored to last live session {expected_ohlcv.isoformat()}."
    elif is_weekend:
        expected_ohlcv = previous_trading_day(ref_date, holidays_file)
        expected_bhav = expected_ohlcv
        label = "Market Closed (Weekend — Last Live Session)"
        note = f"Weekend; anchored to last live session {expected_ohlcv.isoformat()}."
    elif t < NSE_PREOPEN_START:
        expected_ohlcv = previous_trading_day(ref_date, holidays_file)
        expected_bhav = expected_ohlcv
        label = f"Market Closed (Pre-Market {cur_ist.strftime('%H:%M IST')} — Prior Session)"
        note = (
            f"Before 09:15 IST open on {ref_date.isoformat()}; anchored to last "
            f"completed live session {expected_ohlcv.isoformat()}."
        )
    elif NSE_PREOPEN_START <= t < NSE_MARKET_OPEN:
        is_preopen = True
        expected_ohlcv = previous_trading_day(ref_date, holidays_file)
        expected_bhav = expected_ohlcv
        label = f"NSE Pre-Open ({cur_ist.strftime('%H:%M IST')})"
        note = f"Pre-open window; daily bars anchored to {expected_ohlcv.isoformat()}."
    elif NSE_MARKET_OPEN <= t <= NSE_MARKET_CLOSE:
        is_live = True
        expected_ohlcv = ref_date
        expected_bhav = previous_trading_day(ref_date, holidays_file)
        label = f"Live NSE Session ({cur_ist.strftime('%H:%M IST')} | Free Feed ~1–15m Delay)"
        note = (
            f"Regular NSE session open; prices checked against {ref_date.isoformat()} "
            f"(EOD Bhavcopy expected from {expected_bhav.isoformat()} until post-close upload)."
        )
    else:
        expected_ohlcv = ref_date
        if t >= NSE_BHAVCOPY_READY:
            expected_bhav = ref_date
            note = f"Post-close; both OHLCV and EOD Bhavcopy anchored to {ref_date.isoformat()}."
        else:
            expected_bhav = previous_trading_day(ref_date, holidays_file)
            note = (
                f"Post-close ({cur_ist.strftime('%H:%M IST')}); OHLCV anchored to {ref_date.isoformat()} "
                f"(Bhavcopy upload grace window until 19:00 IST)."
            )
        label = f"Market Closed (Post-Close — Session {ref_date.isoformat()})"

    obs_dates: list[date] = []
    for raw in (observed_benchmark_date, observed_bhavcopy_date):
        if raw:
            try:
                obs_dates.append(date.fromisoformat(str(raw)[:10]))
            except ValueError:
                pass
    if obs_dates:
        latest_obs = max(obs_dates)
        if latest_obs < expected_ohlcv and not is_live and ref_date > latest_obs:
            note += (
                f" Live exchange feeds latest date: {latest_obs.isoformat()} "
                f"(verify ad-hoc NSE holiday or upstream feed delay)."
            )
        elif latest_obs > expected_ohlcv and latest_obs <= ref_date:
            expected_ohlcv = latest_obs
            note += f" Updated to observed live exchange session {latest_obs.isoformat()}."

    return MarketSessionInfo(
        timestamp_ist=ts_str,
        as_of_date_ist=ref_date,
        is_historical_replay=False,
        is_live=is_live,
        is_preopen=is_preopen,
        is_holiday=is_holiday,
        holiday_name=holiday_name,
        is_weekend=is_weekend,
        session_label=label,
        expected_ohlcv_date=expected_ohlcv,
        expected_bhavcopy_date=expected_bhav,
        resolution_note=note,
        calendar_coverage=coverage,
    )
