"""Modular scrapers and normalization helpers for Indian equity data sources (v2.0)."""

from .bse_announcements import BSEAnnouncementsClient
from .http_client import PoliteHttpClient
from .nse_bhavcopy import NSEBhavcopyClient
from .optional_sources import (
    ChartinkAdapter,
    InvestingComAdapter,
    MoneycontrolAdapter,
    TickertapeAdapter,
    TradingViewAdapter,
    TrendlyneAdapter,
)
from .screener import ScreenerScraper
from .yfinance_client import YFinanceClient

__all__ = [
    "PoliteHttpClient",
    "ScreenerScraper",
    "NSEBhavcopyClient",
    "YFinanceClient",
    "BSEAnnouncementsClient",
    "TickertapeAdapter",
    "TrendlyneAdapter",
    "MoneycontrolAdapter",
    "TradingViewAdapter",
    "ChartinkAdapter",
    "InvestingComAdapter",
]
