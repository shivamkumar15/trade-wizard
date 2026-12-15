"""Screener.in static HTML scraper (v2.0: adds quarter-date freshness, Net Debt/EBITDA & bank GNPA/NNPA)."""

from __future__ import annotations

import logging
import re
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from .http_client import PoliteHttpClient
from .normalize import (
    clean_crores,
    clean_float,
    clean_percent,
    compute_cagr,
    parse_quarter_label_to_date,
    safe_div,
    sanitize_http_url,
)

logger = logging.getLogger(__name__)


class ScreenerScraper:
    """Extracts 10-year financials, quarter freshness dates, bank NPA rows & peer medians."""

    BASE_URL = "https://www.screener.in/company"

    def __init__(self, http: PoliteHttpClient) -> None:
        self.http = http
        self.consecutive_layout_failures: int = 0
        self.layout_warnings: list[str] = []

    def fetch_company(self, ticker: str) -> dict[str, Any] | None:
        symbol = ticker.strip().upper()
        html: str | None = None
        basis = "consolidated"

        for candidate_basis, suffix in (("consolidated", "consolidated/"), ("standalone", "")):
            url = f"{self.BASE_URL}/{symbol}/{suffix}"
            text = self.http.get_text(
                url,
                delay_range=self.http.cfg.screener_delay_range,
                ttl_hours=self.http.cfg.screener_cache_ttl_hours,
                allow_404=True,
            )
            if text and self._has_populated_ratios(text):
                html = text
                basis = candidate_basis
                self.consecutive_layout_failures = 0
                break
            elif text and len(text) > 1500:
                # Got a substantial HTTP 200 HTML page without id="top-ratios" -> possible layout change!
                self.consecutive_layout_failures += 1
                if self.consecutive_layout_failures == 3:
                    msg = (
                        "LAYOUT CHANGE ALARM: 3 consecutive Screener.in HTTP 200 responses lacked "
                        'id="top-ratios" (HTML selectors may have changed or anti-bot wall returned).'
                    )
                    logger.critical(msg)
                    self.layout_warnings.append(msg)

        if not html:
            logger.warning("Screener.in returned no usable page for %s", symbol)
            return None
        return self.parse_company_html(symbol, html, basis=basis)

    def parse_company_html(self, symbol: str, html: str, *, basis: str = "consolidated") -> dict[str, Any] | None:
        """Pure HTML parser separated from HTTP I/O for deterministic fixture testing."""
        if not self._has_populated_ratios(html):
            return None
        soup = BeautifulSoup(html, "lxml")
        company_name = self._parse_company_name(soup) or symbol
        sector, industry = self._parse_sector_industry(soup)
        top_ratios = self._parse_top_ratios(soup)
        bse_code = self._parse_bse_code(soup)

        pl_df = self._parse_section_table(soup, "profit-loss")
        bs_df = self._parse_section_table(soup, "balance-sheet")
        cf_df = self._parse_section_table(soup, "cash-flow")
        qtr_df = self._parse_section_table(soup, "quarters")
        sh_df = self._parse_section_table(soup, "shareholding")
        peer_pe = self._parse_peer_median_pe(soup)
        growth_boxes = self._parse_growth_ranges(soup)

        # Latest reported quarter header for fundamental freshness checking
        qtr_label, qtr_date = self._parse_latest_quarter_header(qtr_df)

        cmp_val = top_ratios.get("current price")
        mcap_cr = top_ratios.get("market cap")
        pe_ratio = top_ratios.get("stock p/e")
        book_val = top_ratios.get("book value")
        div_yield = top_ratios.get("dividend yield")
        roce = top_ratios.get("roce")
        roe = top_ratios.get("roe")
        pb_ratio = safe_div(cmp_val, book_val) if (book_val is not None and book_val > 0) else None

        sales_series = self._extract_row_series(pl_df, ("sales", "revenue"))
        opm_series = self._extract_row_series(pl_df, ("opm %", "financing margin %"))
        net_profit_series = self._extract_row_series(pl_df, ("net profit",))
        interest_series = self._extract_row_series(pl_df, ("interest",))
        op_profit_series = self._extract_row_series(pl_df, ("operating profit", "financing profit"))
        dep_series = self._extract_row_series(pl_df, ("depreciation",))
        eps_series = self._extract_row_series(pl_df, ("eps in rs",))

        latest_sales = self._latest_non_null(sales_series)
        latest_opm = self._latest_non_null(opm_series)
        latest_np = self._latest_non_null(net_profit_series)
        latest_interest = self._latest_non_null(interest_series)
        latest_op_profit = self._latest_non_null(op_profit_series)
        latest_dep = self._latest_non_null(dep_series)
        latest_eps = self._latest_non_null(eps_series)
        if latest_eps is None and cmp_val is not None and pe_ratio is not None and pe_ratio > 0:
            latest_eps = safe_div(cmp_val, pe_ratio)

        npm_pct = (
            safe_div(latest_np, latest_sales) * 100.0
            if (latest_np is not None and latest_sales is not None and latest_sales > 0)
            else None
        )
        dep_num = latest_dep if latest_dep is not None else 0.0
        ebit = (latest_op_profit - dep_num) if latest_op_profit is not None else None
        interest_coverage = (
            safe_div(ebit, latest_interest)
            if (ebit is not None and latest_interest is not None and latest_interest > 0)
            else None
        )

        # Balance sheet metrics + Net Debt / EBITDA
        eq_cap = self._latest_non_null(self._extract_row_series(bs_df, ("equity capital", "share capital")))
        reserves = self._latest_non_null(self._extract_row_series(bs_df, ("reserves",)))
        borrowings = self._latest_non_null(self._extract_row_series(bs_df, ("borrowings", "debt")))
        cash_eq = self._latest_non_null(
            self._extract_row_series(bs_df, ("cash equivalents", "cash & bank"))
        )
        total_equity = (
            (eq_cap if eq_cap is not None else 0.0) + (reserves if reserves is not None else 0.0)
            if (eq_cap is not None or reserves is not None)
            else None
        )
        debt_to_equity = (
            safe_div(borrowings, total_equity)
            if (borrowings is not None and total_equity is not None and total_equity > 0)
            else None
        )
        net_debt = (
            borrowings - (cash_eq if cash_eq is not None else 0.0)
            if borrowings is not None
            else None
        )
        annual_op_profit = self._latest_annual_non_null(pl_df, ("operating profit", "financing profit"))
        ebitda_for_nd = annual_op_profit if annual_op_profit is not None else latest_op_profit
        net_debt_to_ebitda = (
            safe_div(net_debt, ebitda_for_nd)
            if (net_debt is not None and ebitda_for_nd is not None and ebitda_for_nd > 0)
            else None
        )

        ev_ebitda = None
        if mcap_cr is not None and latest_op_profit is not None and latest_op_profit > 0:
            ev = mcap_cr + (net_debt if net_debt is not None else 0.0)
            if ev > 0:
                ev_ebitda = safe_div(ev, latest_op_profit)

        # Bank-specific quarterly asset quality rows (Screener prints Gross/Net NPA % for banks!)
        gnpa_pct = self._latest_non_null(self._extract_row_series(qtr_df, ("gross npa %", "gnpa %")))
        nnpa_pct = self._latest_non_null(self._extract_row_series(qtr_df, ("net npa %", "nnpa %")))

        # Cash flow
        ocf = self._latest_non_null(self._extract_row_series(cf_df, ("cash from operating activity",)))
        # Strict capex only — never proxy with total investing CF (which includes M&A / treasury FDs!)
        capex = self._latest_non_null(
            self._extract_row_series(cf_df, ("fixed assets purchased", "capital expenditure", "capex"))
        )
        free_cash_flow = None
        if ocf is not None and capex is not None:
            free_cash_flow = ocf + capex if capex < 0 else ocf - capex

        # Growth CAGRs
        rev_cagr_3y = growth_boxes.get(("sales", 3))
        if rev_cagr_3y is None:
            rev_cagr_3y = self._series_cagr(sales_series, 3)
        rev_cagr_5y = growth_boxes.get(("sales", 5))
        if rev_cagr_5y is None:
            rev_cagr_5y = self._series_cagr(sales_series, 5)
        prof_cagr_3y = growth_boxes.get(("profit", 3))
        if prof_cagr_3y is None:
            prof_cagr_3y = self._series_cagr(net_profit_series, 3)
        prof_cagr_5y = growth_boxes.get(("profit", 5))
        if prof_cagr_5y is None:
            prof_cagr_5y = self._series_cagr(net_profit_series, 5)

        peg_ratio = (
            safe_div(pe_ratio, prof_cagr_3y)
            if (pe_ratio is not None and pe_ratio > 0 and prof_cagr_3y is not None and prof_cagr_3y > 0)
            else None
        )

        qtr_sales_yoy = self._qtr_yoy_pct(self._extract_row_series(qtr_df, ("sales", "revenue")))
        qtr_prof_yoy = self._qtr_yoy_pct(self._extract_row_series(qtr_df, ("net profit",)))

        promoter_pct = self._latest_non_null(self._extract_row_series(sh_df, ("promoters",)))
        pledge_pct = self._latest_non_null(self._extract_row_series(sh_df, ("pledged", "pledge", "encumbered")))
        fii_pct = self._latest_non_null(self._extract_row_series(sh_df, ("fiis", "fii")))
        dii_pct = self._latest_non_null(self._extract_row_series(sh_df, ("diis", "dii")))
        public_pct = self._latest_non_null(self._extract_row_series(sh_df, ("public",)))
        fii_dii_pct = (
            (fii_pct if fii_pct is not None else 0.0) + (dii_pct if dii_pct is not None else 0.0)
            if (fii_pct is not None or dii_pct is not None)
            else None
        )

        return {
            "company": {
                "ticker": symbol,
                "company_name": company_name,
                "bse_code": bse_code,
                "sector": sector,
                "industry": industry,
                "market_cap_cr": mcap_cr,
            },
            "fundamentals": {
                "ticker": symbol,
                "basis": basis,
                "latest_quarter_label": qtr_label,
                "latest_quarter_date": qtr_date,
                "cmp": cmp_val,
                "primary_price_source": "screener.in",
                "book_value": book_val,
                "eps": latest_eps,
                "pe_ratio": pe_ratio,
                "industry_pe": peer_pe,
                "median_pe_5y": None,  # Not emitted in default Screener static top-ratios HTML (optional user/API field)
                "pb_ratio": pb_ratio,
                "peg_ratio": peg_ratio,
                "ev_ebitda": ev_ebitda,
                "roe": roe,
                "roce": roce,
                "debt_to_equity": debt_to_equity,
                "net_debt_to_ebitda": net_debt_to_ebitda,
                "interest_coverage": interest_coverage,
                "revenue_cagr_3y": rev_cagr_3y,
                "revenue_cagr_5y": rev_cagr_5y,
                "profit_cagr_3y": prof_cagr_3y,
                "profit_cagr_5y": prof_cagr_5y,
                "qtr_sales_yoy_pct": qtr_sales_yoy,
                "qtr_profit_yoy_pct": qtr_prof_yoy,
                "opm_pct": latest_opm,
                "npm_pct": npm_pct,
                "operating_cash_flow": ocf,
                "free_cash_flow": free_cash_flow,
                "dividend_yield": div_yield,
                "promoter_holding_pct": promoter_pct,
                "promoter_pledge_pct": pledge_pct,  # From shareholding table if present, else --pledge-csv / optional adapter
                "fii_dii_holding_pct": fii_dii_pct,
                "public_holding_pct": public_pct,
                "gnpa_pct": gnpa_pct,
                "nnpa_pct": nnpa_pct,
                "nim_pct": None,
                "casa_pct": None,
                "car_pct": None,
                "source": f"screener.in ({basis})",
            },
            "announcements": self._parse_recent_announcements(soup),
        }

    @staticmethod
    def _has_populated_ratios(html: str) -> bool:
        return 'id="top-ratios"' in html and "Market Cap" in html

    @staticmethod
    def _parse_company_name(soup: BeautifulSoup) -> str | None:
        h1 = soup.find("h1")
        return h1.get_text(" ", strip=True) if h1 else None

    @staticmethod
    def _parse_bse_code(soup: BeautifulSoup) -> str | None:
        for link in soup.select("a[href*='bseindia.com']"):
            text = link.get_text(" ", strip=True)
            m = re.search(r"BSE:\s*(\d{5,6})", text, re.I)
            if m:
                return m.group(1)
            m2 = re.search(r"/(\d{6})/?", str(link.get("href", "")))
            if m2:
                return m2.group(1)
        return None

    @staticmethod
    def _parse_sector_industry(soup: BeautifulSoup) -> tuple[str | None, str | None]:
        peers_sec = soup.find("section", id="peers")
        if not peers_sec:
            return None, None
        links = [a.get_text(" ", strip=True) for a in peers_sec.select("p.sub a") if a.get_text(strip=True)]
        if len(links) >= 2:
            return links[0], links[1]
        if len(links) == 1:
            return links[0], links[0]
        return None, None

    @staticmethod
    def _parse_top_ratios(soup: BeautifulSoup) -> dict[str, float | None]:
        ratios: dict[str, float | None] = {}
        ul = soup.find("ul", id="top-ratios")
        if not ul:
            return ratios
        for li in ul.find_all("li"):
            name_el = li.find("span", class_="name")
            val_el = li.find("span", class_="value") or li.find("span", class_="number")
            if not name_el or not val_el:
                continue
            key = name_el.get_text(" ", strip=True).lower()
            raw_val = val_el.get_text(" ", strip=True)
            if "market cap" in key:
                ratios[key] = clean_crores(raw_val)
            elif "%" in raw_val or "yield" in key or "roe" in key or "roce" in key:
                ratios[key] = clean_percent(raw_val)
            else:
                ratios[key] = clean_float(raw_val)
        return ratios

    @staticmethod
    def _parse_section_table(soup: BeautifulSoup, section_id: str) -> pd.DataFrame | None:
        sec = soup.find("section", id=section_id)
        if not sec:
            return None
        table = sec.find("table", class_="data-table") or sec.find("table")
        if not table:
            return None
        try:
            dfs = pd.read_html(StringIO(str(table)))
            return dfs[0] if dfs else None
        except ValueError:
            return None

    @staticmethod
    def _parse_latest_quarter_header(qtr_df: pd.DataFrame | None) -> tuple[str | None, str | None]:
        if qtr_df is None or qtr_df.empty or len(qtr_df.columns) < 2:
            return None, None
        for col in reversed(list(qtr_df.columns[1:])):
            lbl = str(col).strip()
            iso = parse_quarter_label_to_date(lbl)
            if iso:
                return lbl, iso
        return None, None

    @staticmethod
    def _parse_peer_median_pe(soup: BeautifulSoup) -> float | None:
        sec = soup.find("section", id="peers")
        if not sec:
            return None
        table = sec.find("table")
        if not table:
            return None
        try:
            dfs = pd.read_html(StringIO(str(table)))
            if not dfs:
                return None
            df = dfs[0]
            pe_col = next((c for c in df.columns if "p/e" in str(c).lower()), None)
            if pe_col is None:
                return None
            vals = [clean_float(v) for v in df[pe_col].tolist()]
            valid = [v for v in vals if v is not None and 1.0 < v < 150.0]
            return round(float(np.median(valid)), 2) if valid else None
        except Exception:
            return None

    @staticmethod
    def _parse_growth_ranges(soup: BeautifulSoup) -> dict[tuple[str, int], float]:
        out: dict[tuple[str, int], float] = {}
        sec = soup.find("section", id="profit-loss")
        if not sec:
            return out
        for tbl in sec.select("table.ranges-table"):
            header = tbl.find("th")
            if not header:
                continue
            htxt = header.get_text(" ", strip=True).lower()
            kind = "sales" if "sales" in htxt else ("profit" if "profit" in htxt else None)
            if not kind:
                continue
            for tr in tbl.find_all("tr")[1:]:
                tds = tr.find_all("td")
                if len(tds) < 2:
                    continue
                label = tds[0].get_text(" ", strip=True).lower()
                val = clean_percent(tds[1].get_text(" ", strip=True))
                if val is None:
                    continue
                for yr in (3, 5, 10):
                    if f"{yr} year" in label:
                        out[(kind, yr)] = val
        return out

    @staticmethod
    def _extract_row_series(df: pd.DataFrame | None, keywords: tuple[str, ...]) -> list[float | None]:
        if df is None or df.empty or df.shape[1] < 2:
            return []
        label_col = df.columns[0]
        for _, row in df.iterrows():
            label = re.sub(r"[+\s]+$", "", str(row[label_col]).strip().lower())
            if any(label == kw or label.startswith(kw) for kw in keywords):
                return [clean_float(v) for v in row.iloc[1:].tolist()]
        return []

    @staticmethod
    def _latest_annual_non_null(df: pd.DataFrame | None, keywords: tuple[str, ...]) -> float | None:
        """Extract latest FY annual column value, skipping any trailing 'TTM' column."""
        if df is None or df.empty or df.shape[1] < 2:
            return None
        annual_cols = [c for c in df.columns[1:] if "ttm" not in str(c).strip().lower()]
        if not annual_cols:
            return None
        label_col = df.columns[0]
        for _, row in df.iterrows():
            label = re.sub(r"[+\s]+$", "", str(row[label_col]).strip().lower())
            if any(label == kw or label.startswith(kw) for kw in keywords):
                for col in reversed(annual_cols):
                    v = clean_float(row[col])
                    if v is not None:
                        return v
        return None

    @staticmethod
    def _latest_non_null(series: list[float | None]) -> float | None:
        for val in reversed(series):
            if val is not None:
                return val
        return None

    @staticmethod
    def _series_cagr(series: list[float | None], years: int) -> float | None:
        valid = [v for v in series if v is not None]
        if len(valid) <= years:
            return None
        return compute_cagr(valid[-(years + 1)], valid[-1], years)

    @staticmethod
    def _qtr_yoy_pct(series: list[float | None]) -> float | None:
        valid = [v for v in series if v is not None]
        if len(valid) < 5:
            return None
        prev, curr = valid[-5], valid[-1]
        if prev is None or curr is None or prev <= 0:
            return None
        return round(((curr - prev) / abs(prev)) * 100.0, 2)

    @staticmethod
    def _parse_recent_announcements(soup: BeautifulSoup) -> list[dict[str, str]]:
        items: list[dict[str, str]] = []
        sec = soup.find("section", id="documents")
        if not sec:
            return items
        for li in sec.select("ul.list-links li")[:5]:
            a = li.find("a")
            if not a:
                continue
            headline = a.get_text(" ", strip=True)
            if not headline:
                continue
            items.append(
                {
                    "headline": headline[:240],
                    "url": sanitize_http_url(str(a.get("href") or "")),
                    "source": "screener.in",
                }
            )
        return items
