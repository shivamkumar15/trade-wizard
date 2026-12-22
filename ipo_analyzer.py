"""Indian Equity IPO Quantitative & Fundamental Analysis Engine (NSE/BSE Mainboard & SME).

Evaluates upcoming and open Indian IPOs across 5 institutional pillars (0-100 score):
    1. Valuation vs. Listed Peers (30%): Upper-band P/E discount/premium vs. industry peers.
    2. Issue Structure & Governance (25%): Fresh Issue % vs. OFS %, post-IPO promoter skin-in-the-game, post-IPO D/E.
    3. Financial Quality & Growth (25%): 3Y Revenue/PAT CAGR, ROE/ROCE, positive operating cash flow.
    4. Institutional Demand & Subscription (15%): QIB / NII / Retail subscription multiples & anchor book quality.
    5. Listing-Gain Sentiment / GMP Sanity Check (5%): Advisory GMP gauge with explicit hype/overpricing guard.

Hard risk flags (automatically cap or downgrade verdict):
    * Negative Operating Cash Flow (OCF <= 0)
    * Heavy Promoter Cash-Out (OFS > 75% of issue size)
    * Severe Overvaluation (IPO P/E > 1.5x Peer Avg P/E or loss-making P/E <= 0)
    * Weak Institutional Conviction (QIB subscription < 1.0x on final day)
    * SME Liquidity Caution (flagged automatically for SME segment)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scrapers.normalize import clean_float, is_valid_number

logger = logging.getLogger(__name__)


def _scale(val: float | None, lo: float, hi: float, *, invert: bool = False) -> float | None:
    if not is_valid_number(val):
        return None
    v = float(val)
    if hi <= lo:
        return 50.0
    norm = (v - lo) / (hi - lo)
    if invert:
        norm = 1.0 - norm
    return round(float(np.clip(norm * 100.0, 0.0, 100.0)), 2)


def get_demo_ipo_records(run_date: str) -> list[dict[str, Any]]:
    """Strictly fictional SAMPLE_* IPO fixtures for offline `--demo` validation."""
    return [
        {
            "company_name": "SAMPLE_PRECISION_AERO Ltd",
            "segment": "MAINBOARD",
            "sector": "Aerospace & Defense",
            "open_date": run_date,
            "close_date": run_date,
            "listing_date": run_date,
            "price_band_low": 495.0,
            "price_band_high": 520.0,
            "lot_size": 28,
            "issue_size_cr": 1450.0,
            "fresh_issue_cr": 1100.0,
            "ofs_cr": 350.0,
            "pe_upper": 29.5,
            "peer_avg_pe": 44.0,
            "rev_cagr_3y_pct": 28.4,
            "pat_cagr_3y_pct": 36.2,
            "roe_pct": 24.5,
            "roce_pct": 29.0,
            "debt_to_equity_post": 0.12,
            "ocf_positive": True,
            "promoter_holding_post_pct": 66.5,
            "qib_sub_x": 58.4,
            "nii_sub_x": 31.2,
            "retail_sub_x": 11.8,
            "gmp_pct": 26.0,
            "anchor_quality": "STRONG",
            "notes": "Fictional demo fixture: high fresh issue, peer discount, strong QIB book.",
        },
        {
            "company_name": "SAMPLE_METRO_RETAIL Ltd",
            "segment": "MAINBOARD",
            "sector": "Retailing",
            "open_date": run_date,
            "close_date": run_date,
            "listing_date": run_date,
            "price_band_low": 610.0,
            "price_band_high": 640.0,
            "lot_size": 23,
            "issue_size_cr": 2100.0,
            "fresh_issue_cr": 400.0,
            "ofs_cr": 1700.0,
            "pe_upper": 78.0,
            "peer_avg_pe": 46.0,
            "rev_cagr_3y_pct": 16.0,
            "pat_cagr_3y_pct": 12.5,
            "roe_pct": 13.0,
            "roce_pct": 14.5,
            "debt_to_equity_post": 0.95,
            "ocf_positive": True,
            "promoter_holding_post_pct": 51.0,
            "qib_sub_x": 2.4,
            "nii_sub_x": 4.1,
            "retail_sub_x": 3.5,
            "gmp_pct": 6.0,
            "anchor_quality": "MODERATE",
            "notes": "Fictional demo fixture: 81% OFS cash-out at steep 70% P/E premium.",
        },
        {
            "company_name": "SAMPLE_SME_ROBOTICS Ltd",
            "segment": "SME",
            "sector": "Industrial Automation",
            "open_date": run_date,
            "close_date": run_date,
            "listing_date": run_date,
            "price_band_low": 138.0,
            "price_band_high": 145.0,
            "lot_size": 1000,
            "issue_size_cr": 62.0,
            "fresh_issue_cr": 62.0,
            "ofs_cr": 0.0,
            "pe_upper": 22.0,
            "peer_avg_pe": 31.0,
            "rev_cagr_3y_pct": 34.0,
            "pat_cagr_3y_pct": 41.0,
            "roe_pct": 21.0,
            "roce_pct": 24.0,
            "debt_to_equity_post": 0.35,
            "ocf_positive": False,
            "promoter_holding_post_pct": 71.0,
            "qib_sub_x": 14.2,
            "nii_sub_x": 45.0,
            "retail_sub_x": 38.0,
            "gmp_pct": 55.0,
            "anchor_quality": "MODERATE",
            "notes": "Fictional demo fixture: SME lot ₹1.45L, negative OCF + high GMP caution.",
        },
    ]


class IPOAnalyzer:
    """Deterministic Indian Mainboard & SME IPO scoring and risk-gating engine."""

    def load_csv(self, path: Path | None) -> list[dict[str, Any]]:
        if path is None or not path.exists():
            return []
        try:
            df = pd.read_csv(path, comment="#")
        except Exception as exc:
            logger.warning("Could not read IPO CSV %s: %s", path, exc)
            return []
        if df.empty:
            return []
        df.columns = [str(c).strip().lower() for c in df.columns]
        rows: list[dict[str, Any]] = []
        for r in df.to_dict(orient="records"):
            name = str(r.get("company_name") or "").strip()
            if not name:
                continue
            ocf_raw = r.get("ocf_positive")
            ocf_pos: bool | None = None
            if pd.notna(ocf_raw):
                ocf_str = str(ocf_raw).strip().lower()
                if ocf_str in ("1", "true", "yes", "y"):
                    ocf_pos = True
                elif ocf_str in ("0", "false", "no", "n"):
                    ocf_pos = False
            rows.append(
                {
                    "company_name": name,
                    "segment": str(r.get("segment") or "MAINBOARD").strip().upper(),
                    "sector": str(r.get("sector") or "Unclassified").strip(),
                    "open_date": str(r.get("open_date") or "").strip() or None,
                    "close_date": str(r.get("close_date") or "").strip() or None,
                    "listing_date": str(r.get("listing_date") or "").strip() or None,
                    "price_band_low": clean_float(r.get("price_band_low")),
                    "price_band_high": clean_float(r.get("price_band_high")),
                    "lot_size": int(clean_float(r.get("lot_size")) or 0),
                    "issue_size_cr": clean_float(r.get("issue_size_cr")),
                    "fresh_issue_cr": clean_float(r.get("fresh_issue_cr")),
                    "ofs_cr": clean_float(r.get("ofs_cr")),
                    "pe_upper": clean_float(r.get("pe_upper")),
                    "peer_avg_pe": clean_float(r.get("peer_avg_pe")),
                    "rev_cagr_3y_pct": clean_float(r.get("rev_cagr_3y_pct")),
                    "pat_cagr_3y_pct": clean_float(r.get("pat_cagr_3y_pct")),
                    "roe_pct": clean_float(r.get("roe_pct")),
                    "roce_pct": clean_float(r.get("roce_pct")),
                    "debt_to_equity_post": clean_float(r.get("debt_to_equity_post")),
                    "ocf_positive": ocf_pos,
                    "promoter_holding_post_pct": clean_float(r.get("promoter_holding_post_pct")),
                    "qib_sub_x": clean_float(r.get("qib_sub_x")),
                    "nii_sub_x": clean_float(r.get("nii_sub_x")),
                    "retail_sub_x": clean_float(r.get("retail_sub_x")),
                    "gmp_pct": clean_float(r.get("gmp_pct")),
                    "anchor_quality": str(r.get("anchor_quality") or "UNKNOWN").strip().upper(),
                    "notes": str(r.get("notes") or "").strip(),
                }
            )
        return rows

    def evaluate_single(self, rec: dict[str, Any]) -> dict[str, Any]:
        """Score a single Indian IPO and return structured verdict, lot outlay, and hard risk flags."""
        segment = str(rec.get("segment") or "MAINBOARD").upper()
        p_hi = clean_float(rec.get("price_band_high"))
        lot_sz = int(rec.get("lot_size") or 0)
        min_invest_inr = round(p_hi * lot_sz, 2) if (p_hi and lot_sz > 0) else None

        issue_cr = clean_float(rec.get("issue_size_cr"))
        fresh_cr = clean_float(rec.get("fresh_issue_cr"))
        ofs_cr = clean_float(rec.get("ofs_cr"))
        if issue_cr and issue_cr > 0:
            fresh_pct = round((fresh_cr or 0.0) / issue_cr * 100.0, 1)
            ofs_pct = round((ofs_cr or 0.0) / issue_cr * 100.0, 1)
        else:
            fresh_pct = ofs_pct = None

        risk_flags: list[str] = []
        hard_avoid = False

        # 1. Valuation vs Peers (30%)
        pe = clean_float(rec.get("pe_upper"))
        peer_pe = clean_float(rec.get("peer_avg_pe"))
        pe_vs_peer_pct: float | None = None
        if pe is not None and pe <= 0:
            val_score = 15.0
            risk_flags.append("Loss-making / Negative P/E")
            hard_avoid = True
        elif pe is not None and peer_pe is not None and peer_pe > 0:
            pe_vs_peer_pct = round((pe / peer_pe - 1.0) * 100.0, 1)
            # -30% discount -> 100, +60% premium -> 0
            val_score = _scale(pe_vs_peer_pct, -30.0, 60.0, invert=True) or 50.0
            if pe > peer_pe * 1.5:
                risk_flags.append(f"Steep valuation ({pe:.1f}x vs peer {peer_pe:.1f}x, +{pe_vs_peer_pct:.0f}%)")
        elif pe is not None:
            val_score = _scale(pe, 15.0, 65.0, invert=True) or 50.0
        else:
            val_score = 45.0
            risk_flags.append("Valuation P/E unavailable")

        # 2. Issue Structure & Governance (25%)
        gov_parts: list[tuple[float | None, float]] = [
            (_scale(fresh_pct, 10.0, 85.0), 0.45),
            (_scale(clean_float(rec.get("promoter_holding_post_pct")), 30.0, 72.0), 0.30),
            (_scale(clean_float(rec.get("debt_to_equity_post")), 0.0, 1.8, invert=True), 0.25),
        ]
        g_num = sum(v * w for v, w in gov_parts if v is not None)
        g_den = sum(w for v, w in gov_parts if v is not None)
        gov_score = round(g_num / g_den, 2) if g_den > 0 else 50.0

        if ofs_pct is not None and ofs_pct > 75.0:
            risk_flags.append(f"Heavy OFS cash-out ({ofs_pct:.0f}% OFS)")
        de_post = clean_float(rec.get("debt_to_equity_post"))
        if de_post is not None and de_post > 1.5:
            risk_flags.append(f"Elevated post-IPO D/E ({de_post:.2f}x)")

        # 3. Financial Quality & Growth (25%)
        fin_parts: list[tuple[float | None, float]] = [
            (_scale(clean_float(rec.get("rev_cagr_3y_pct")), 5.0, 35.0), 0.25),
            (_scale(clean_float(rec.get("pat_cagr_3y_pct")), 5.0, 40.0), 0.25),
            (_scale(clean_float(rec.get("roe_pct")), 8.0, 26.0), 0.25),
            (_scale(clean_float(rec.get("roce_pct")), 10.0, 30.0), 0.25),
        ]
        f_num = sum(v * w for v, w in fin_parts if v is not None)
        f_den = sum(w for v, w in fin_parts if v is not None)
        fin_score = round(f_num / f_den, 2) if f_den > 0 else 50.0
        if rec.get("ocf_positive") is False:
            fin_score = round(max(0.0, fin_score - 20.0), 2)
            risk_flags.append("Negative Operating Cash Flow")

        # 4. Institutional Demand & Subscription (15%)
        qib = clean_float(rec.get("qib_sub_x"))
        nii = clean_float(rec.get("nii_sub_x"))
        ret = clean_float(rec.get("retail_sub_x"))
        anchor = str(rec.get("anchor_quality") or "UNKNOWN").upper()
        anchor_s = {"STRONG": 90.0, "MODERATE": 60.0, "WEAK": 25.0}.get(anchor)
        dem_parts: list[tuple[float | None, float]] = [
            (_scale(qib, 1.0, 50.0), 0.50),
            (_scale(nii, 1.0, 30.0), 0.20),
            (_scale(ret, 1.0, 15.0), 0.15),
            (anchor_s, 0.15),
        ]
        d_num = sum(v * w for v, w in dem_parts if v is not None)
        d_den = sum(w for v, w in dem_parts if v is not None)
        demand_score = round(d_num / d_den, 2) if d_den > 0 else 50.0
        if qib is not None and qib < 1.0:
            risk_flags.append(f"Weak QIB demand ({qib:.2f}x < 1.0x)")

        # 5. GMP Sanity Check (5% — strictly advisory, never overrides weak fundamentals!)
        gmp = clean_float(rec.get("gmp_pct"))
        gmp_score = _scale(gmp, -5.0, 40.0) if gmp is not None else 50.0
        if gmp is not None and gmp > 50.0 and val_score < 45.0:
            risk_flags.append(f"Hype/Overpricing risk (GMP +{gmp:.0f}% vs weak valuation)")
        if segment == "SME":
            risk_flags.append("SME Segment — High lot size & post-listing illiquidity risk")

        composite = round(
            float(
                np.clip(
                    0.30 * val_score
                    + 0.25 * gov_score
                    + 0.25 * fin_score
                    + 0.15 * demand_score
                    + 0.05 * gmp_score,
                    0.0,
                    100.0,
                )
            ),
            2,
        )

        # Verdict logic with hard safety caps
        if hard_avoid or composite < 45.0 or (ofs_pct is not None and ofs_pct > 75.0 and val_score < 40.0):
            verdict = "AVOID"
            bucket = "AVOID"
        elif composite >= 70.0 and val_score >= 55.0 and fin_score >= 60.0 and rec.get("ocf_positive") is not False:
            verdict = "SUBSCRIBE (Long-Term + Listing)"
            bucket = "SUBSCRIBE"
        elif composite >= 58.0 and (qib or 0.0) >= 10.0 and (gmp or 0.0) >= 15.0 and rec.get("ocf_positive") is not False:
            verdict = "SUBSCRIBE (Listing Gain Only)"
            bucket = "LISTING_ONLY"
        else:
            verdict = "APPLY WITH CAUTION"
            bucket = "CAUTION"

        return {
            **rec,
            "min_investment_inr": min_invest_inr,
            "fresh_issue_pct": fresh_pct,
            "ofs_pct": ofs_pct,
            "pe_vs_peer_pct": pe_vs_peer_pct,
            "valuation_score": val_score,
            "governance_score": gov_score,
            "financial_score": fin_score,
            "demand_score": demand_score,
            "composite_score": composite,
            "verdict": verdict,
            "bucket": bucket,
            "risk_flags": risk_flags,
        }

    def run(
        self,
        *,
        run_date: str,
        ipo_csv: Path | None = None,
        demo: bool = False,
    ) -> dict[str, Any]:
        raw_records = get_demo_ipo_records(run_date) if demo else self.load_csv(ipo_csv)
        evaluated = [self.evaluate_single(r) for r in raw_records]
        evaluated.sort(key=lambda x: (-x["composite_score"], x["company_name"]))
        return {
            "enabled": True,
            "source_label": "Demo Fixtures (SAMPLE_*)" if demo else (str(ipo_csv.name) if ipo_csv else "None"),
            "total": len(evaluated),
            "subscribe_count": sum(1 for x in evaluated if x["bucket"] == "SUBSCRIBE"),
            "listing_only_count": sum(1 for x in evaluated if x["bucket"] == "LISTING_ONLY"),
            "caution_count": sum(1 for x in evaluated if x["bucket"] == "CAUTION"),
            "avoid_count": sum(1 for x in evaluated if x["bucket"] == "AVOID"),
            "ipos": evaluated,
        }
