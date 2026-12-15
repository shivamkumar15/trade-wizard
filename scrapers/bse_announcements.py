"""BSE India corporate announcements & backup quote client."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

from nse_calendar import today_ist
from .http_client import PoliteHttpClient
from .normalize import clean_float, sanitize_http_url, tag_sentiment

logger = logging.getLogger(__name__)


class BSEAnnouncementsClient:
    """Queries public BSE India JSON endpoints using required Referer header."""

    ANN_URL = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
    HEADER_URL = "https://api.bseindia.com/BseIndiaAPI/api/getScripHeaderData/w"
    PDF_BASE = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http
        self._consecutive_failures = 0
        self._circuit_open = False
        self._headers = {
            "Referer": "https://www.bseindia.com/",
            "Origin": "https://www.bseindia.com",
            "Accept": "application/json, text/plain, */*",
        }

    def fetch_announcements(
        self,
        bse_code: str,
        lookback_days: int = 45,
        limit: int = 5,
        as_of: date | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch recent corporate announcements for a 6-digit numeric BSE scrip code."""
        if self._circuit_open:
            return []
        code = str(bse_code or "").strip()
        if not code.isdigit():
            return []

        end_dt = as_of or today_ist()
        start_dt = end_dt - timedelta(days=lookback_days)
        params = {
            "pageno": 1,
            "strCat": "-1",
            "strPrevDate": start_dt.strftime("%Y%m%d"),
            "strScrip": code,
            "strSearch": "P",
            "strToDate": end_dt.strftime("%Y%m%d"),
            "strType": "C",
            "subcategory": "-1",
        }
        payload = self.http.get_json(
            self.ANN_URL,
            params=params,
            headers=self._headers,
            delay_range=self.http.cfg.bse_delay_range,
            ttl_hours=6.0,
            check_robots=False,
        )
        if payload is None:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 2:
                self._circuit_open = True
                logger.warning("BSE API blocked/unreachable (2 consecutive failures); skipping remaining BSE calls this run.")
            return []
        self._consecutive_failures = 0
        if not isinstance(payload, dict) or not payload.get("Table"):
            return []

        results: list[dict[str, Any]] = []
        for row in payload["Table"][:limit]:
            headline = str(row.get("NEWSSUB") or row.get("HEADLINE") or "").strip()
            if not headline:
                continue
            raw_dt = str(row.get("NEWS_DT") or row.get("DT_TM") or "")[:10]
            ann_date = raw_dt if len(raw_dt) == 10 else end_dt.isoformat()
            attach = str(row.get("ATTACHMENTNAME") or "").strip()
            url = f"{self.PDF_BASE}{attach}" if attach else "https://www.bseindia.com/corporates"
            label, score = tag_sentiment(headline)
            results.append(
                {
                    "date": ann_date,
                    "headline": headline[:240],
                    "url": sanitize_http_url(url),
                    "source": "bseindia.com",
                    "sentiment_tag": label,
                    "sentiment_score": score,
                }
            )
        return results

    def fetch_backup_quote(self, bse_code: str) -> dict[str, float | None]:
        """Fetch backup LTP/PrevClose from BSE `getScripHeaderData/w`."""
        code = str(bse_code or "").strip()
        if not code.isdigit():
            return {}
        payload = self.http.get_json(
            self.HEADER_URL,
            params={"Debtflag": "", "scripcode": code, "seriesid": ""},
            headers=self._headers,
            delay_range=self.http.cfg.bse_delay_range,
            ttl_hours=1.0,
            check_robots=False,
        )
        if not isinstance(payload, dict):
            return {}
        curr = payload.get("CurrRate") or {}
        hdr = payload.get("Header") or {}
        return {
            "ltp": clean_float(curr.get("LTP")),
            "prev_close": clean_float(hdr.get("PrevClose")),
            "open": clean_float(hdr.get("Open")),
        }
