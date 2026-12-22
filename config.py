"""Central configuration for the Indian Equity Quantitative Research Pipeline (v2.0).

Single source of truth for scoring weights, valuation cutoffs, trading-cost assumptions,
sector classifications (Lender BFSI vs. Fee-Based Financials vs. Capital-Intensive),
freshness limits, and database/API settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "cache" / "http"
CHECKPOINT_DIR = BASE_DIR / "cache" / "checkpoints"
REPORT_DIR = BASE_DIR / "reports"
CHART_DIR = REPORT_DIR / "charts"
LOG_DIR = BASE_DIR / "logs"

DEFAULT_NIFTY50_CSV = DATA_DIR / "default_nifty50.csv"
NSE_HOLIDAYS_JSON = DATA_DIR / "nse_holidays.json"
INDIA_FLAGS_CSV = DATA_DIR / "india_market_flags.csv"
EVENT_CALENDAR_JSON = DATA_DIR / "event_calendar.json"
IPO_WATCHLIST_CSV = DATA_DIR / "ipos_watchlist.csv"

# Single source of truth for valuation thresholds (shared by analyzer.py & audit_gate.py)
VALUATION_UNDERVALUED_MIN: float = 62.0
VALUATION_FAIR_MIN: float = 38.0

# Official NSE archive constituent CSV URLs (no login/cookie required)
NSE_INDEX_CSV_URLS: dict[str, str] = {
    "nifty50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "niftynext50": "https://nsearchives.nseindia.com/content/indices/ind_niftynext50list.csv",
    "nifty100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "nifty200": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "midcap150": "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    "smallcap250": "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    "nifty500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
}

# Official public NSE derivatives archive CSVs (auto-refresh F&O eligibility & daily ban list)
NSE_FNO_MKTLOTS_URL: str = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
NSE_FNO_SECBAN_LATEST_URL: str = "https://nsearchives.nseindia.com/content/fo/fo_secban.csv"
NSE_FNO_SECBAN_DATED_URL: str = "https://nsearchives.nseindia.com/content/fo/fo_secban_{ddmmyyyy}.csv"

# Separate leveraged lenders (exempt from industrial D/E) from fee-based financials (NOT exempt!)
FEE_BASED_FIN_KEYWORDS: tuple[str, ...] = (
    "exchange",
    "depository",
    "asset management",
    "amc",
    "mutual fund",
    "broking",
    "brokerage",
    "wealth management",
    "ratings",
    "credit rating",
    "rta",
    "registry",
    "payments",
    "digital payments",
    "clearing",
    "holding company",
    "investment company",
    "fintech",
    "financial technology",
)

LENDER_BFSI_KEYWORDS: tuple[str, ...] = (
    "bank",
    "banking",
    "nbfc",
    "non banking financial",
    "housing finance",
    "microfinance",
    "lending",
    "insurance",
    "life insurance",
    "general insurance",
    "consumer finance",
    "small finance",
    "vehicle finance",
    "gold loan",
)

# Legitimately leveraged / lumpy cash-flow sectors (higher D/E + Net Debt/EBITDA allowance)
CAPITAL_INTENSIVE_KEYWORDS: tuple[str, ...] = (
    "infrastructure",
    "engineering & construction",
    "construction",
    "epc",
    "power",
    "utilities",
    "telecom",
    "telecommunication",
    "real estate",
    "realty",
    "ports",
    "aviation",
    "oil & gas",
    "refining",
    "cement",
)

# Asset-light compounders where Graham Number penalizes high ROE / low book value
ASSET_LIGHT_KEYWORDS: tuple[str, ...] = (
    "information technology",
    "it services",
    "software",
    "fmcg",
    "consumer goods",
    "packaged foods",
    "internet",
    "exchange",
    "asset management",
    "paints",
)

# Cyclical sectors prone to low P/E traps on peak earnings
CYCLICAL_KEYWORDS: tuple[str, ...] = (
    "metals",
    "mining",
    "steel",
    "ferrous",
    "aluminium",
    "coal",
    "oil",
    "commodities",
    "shipping",
    "sugar",
    "fertilizer",
    "chemicals",
)

BLOCKED_SURVEILLANCE_FLAGS: frozenset[str] = frozenset({"ASM_1", "ASM_2", "GSM", "T2T"})

USER_AGENTS: tuple[str, ...] = (
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6_1) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (X11; Linux x86_64; rv:129.0) "
        "Gecko/20100101 Firefox/129.0"
    ),
)


@dataclass(frozen=True)
class DatabaseConfig:
    """Database connection settings. Switch to PostgreSQL via DATABASE_URL env var."""

    url: str = field(
        default_factory=lambda: (os.getenv("DATABASE_URL") or "").strip()
        or f"sqlite:///{(DATA_DIR / 'equity_research.db').as_posix()}"
    )
    echo: bool = False
    bulk_chunk_size: int = 500


@dataclass(frozen=True)
class ScrapingConfig:
    """Polite rate limits, retry parameters, caching TTL, and abort guardrails."""

    timeout_seconds: int = 25
    max_retries: int = 3
    backoff_base_seconds: float = 2.0
    screener_delay_range: tuple[float, float] = (2.5, 4.0)
    nse_delay_range: tuple[float, float] = (2.0, 3.2)
    bse_delay_range: tuple[float, float] = (1.5, 2.5)
    yfinance_chunk_size: int = 15
    yfinance_chunk_delay: tuple[float, float] = (1.5, 2.5)
    optional_adapter_delay: tuple[float, float] = (2.5, 4.0)
    cache_ttl_hours: float = 2.0
    screener_cache_ttl_hours: float = 2.0  # Keep Screener ratios fresh (was hardcoded 24h!)
    bhavcopy_lookback_days: int = 12
    ohlcv_history_period: str = "5y"  # Multi-year history for >= 24 walk-forward periods
    incremental_ohlcv_overlap_days: int = 5
    ohlcv_seam_tolerance_pct: float = 0.25  # Re-pull full history if adjusted overlap differs >0.25%
    max_ingest_failure_ratio: float = 0.20  # Abort run if >20% of universe fails ingestion
    respect_robots_txt: bool = True
    enable_disk_cache: bool = True


@dataclass(frozen=True)
class ValidationConfig:
    """Strict trading-grade thresholds for Gate A (Two-Step Data Verification)."""

    max_single_day_jump_pct: float = 20.0
    stale_sessions_warn: int = 1        # Lagging 1 live NSE session -> WARN
    stale_sessions_quarantine: int = 2  # Lagging 2+ live NSE sessions -> QUARANTINED
    max_fundamental_age_days_warn: int = 135  # > ~1.5 quarters since latest reported quarter
    max_fundamental_age_days_heavy: int = 240
    max_intraday_lag_minutes: int = 30
    min_ohlcv_bars: int = 60
    # Strict cross-source price discrepancy limits (independent vendor only!)
    price_drift_eod_warn_pct: float = 1.0
    price_drift_eod_quarantine_pct: float = 3.0
    price_drift_intraday_warn_pct: float = 2.0
    price_drift_intraday_quarantine_pct: float = 5.0
    volume_drift_warn_pct: float = 15.0
    ratio_drift_warn_pct: float = 20.0
    shareholding_sum_tolerance_pct: float = 3.0
    min_fundamental_completeness_pct: float = 45.0
    extreme_pe_upper: float = 300.0
    extreme_roe_upper: float = 120.0
    calendar_lookahead_warn_days: int = 30


@dataclass(frozen=True)
class AnalysisConfig:
    """Parameters for Phase 3 orthogonalized factor, valuation & market-regime models."""

    risk_free_rate_pct: float = 6.8   # Indian 10Y G-Sec yield proxy (override via --rf-rate)
    equity_risk_premium_pct: float = 5.2  # CoE = rf + ERP = 12.0% default
    max_terminal_growth_pct: float = 6.0  # Long-run terminal growth g_L for H-model justified P/B
    h_model_half_life_years: float = 2.5  # Two-stage H-model fade half-life for high-ROE compounders
    max_near_term_growth_pct: float = 16.0
    benchmark_ticker: str = "^NSEI"
    vix_ticker: str = "^INDIAVIX"
    rs_lookback_days: int = 63
    large_cap_min_cr: float = 50_000.0
    mid_cap_min_cr: float = 15_000.0
    ta_backend: str = "numpy"  # "numpy" or "pandas-ta"
    sector_percentile_min_group: int = 3  # Min peers in same sector for within-sector percentile
    cross_sectional_blend: float = 0.55   # 55% cross-sectional percentile + 45% absolute anchor
    # Phase 3.5 chart mode:
    #   "advisory" (default) -> inspects prelim Top N for visual overlay with ZERO asymmetric rank bias
    #   "uniform"            -> inspects ALL eligible stocks and blends chart_adj uniformly
    chart_score_mode: str = "advisory"
    experimental_chart_score: bool = False  # Must opt in explicitly to alter numeric scores
    prelim_chart_top_n: int = 5
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_VISION_MODEL", "gemini-2.0-flash")
    )
    use_gemini_vision: bool = False

    @property
    def cost_of_equity_pct(self) -> float:
        return self.risk_free_rate_pct + self.equity_risk_premium_pct


@dataclass(frozen=True)
class HorizonWeights:
    """Normalized scoring weights (must sum to 1.0)."""

    fundamental: float
    valuation: float
    technical: float

    def validate(self) -> None:
        total = self.fundamental + self.valuation + self.technical
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total:.4f}")


@dataclass(frozen=True)
class ScoringConfig:
    """Hard disqualifiers, sector caps, trading costs, confidence shrinkage & weights."""

    # Hard disqualifiers
    min_avg_volume_20d: float = 50_000.0
    min_avg_turnover_cr: float = 2.0
    max_promoter_pledge_pct: float = 20.0
    require_pledge_data: bool = False  # True -> fail closed when promoter pledge is missing
    # Non-BFSI leverage rules (standard vs capital-intensive sectors)
    max_debt_to_equity_standard: float = 2.0
    max_debt_to_equity_cap_intensive: float = 3.5
    max_net_debt_ebitda_standard: float = 3.5
    max_net_debt_ebitda_cap_intensive: float = 5.5
    min_interest_coverage_non_bfsi: float = 1.5
    require_positive_ocf_standard: bool = True
    event_risk_window_days: int = 5  # Flag earnings / ex-date within N calendar days

    # Confidence shrinkage floor (shrinks low-confidence scores toward 50.0 neutral)
    min_shrink_factor: float = 0.35

    # Portfolio diversification cap for Master Top N
    max_per_sector_top_n: int = 3

    # Position sizing display (illustrative ₹1,00,000 equity capital, 1% risk per trade)
    ref_capital_inr: float = 100_000.0
    risk_per_trade_pct: float = 1.0

    # Realistic Indian round-trip transaction costs + slippage (%) deducted from target/reward
    roundtrip_cost_intraday_pct: float = 0.10  # Brokerage + STT (sell side) + exch + GST + stamp + slip
    roundtrip_cost_swing_pct: float = 0.30     # Delivery STT (both sides) + DP + slippage

    # Weights
    master: HorizonWeights = field(default_factory=lambda: HorizonWeights(0.45, 0.20, 0.35))
    intraday: HorizonWeights = field(default_factory=lambda: HorizonWeights(0.10, 0.05, 0.85))
    swing: HorizonWeights = field(default_factory=lambda: HorizonWeights(0.20, 0.15, 0.65))
    long_term: HorizonWeights = field(default_factory=lambda: HorizonWeights(0.55, 0.30, 0.15))

    top_n_master: int = 10
    top_n_buy_sell: int = 5
    min_buy_sell_rr_net: float = 1.25  # Minimum NET after-cost R:R required to qualify as a trade

    # Tighter MIS intraday ATR multiples vs multi-day swing ATR multiples
    atr_stop_mult_intraday: float = 0.45
    atr_target_mult_intraday: float = 0.85
    atr_stop_mult_swing: float = 1.4
    atr_target_mult_swing: float = 2.6
    atr_stop_mult_master: float = 1.8
    atr_target_mult_master: float = 3.2

    # Sell-signal anti-oversold guard (avoid shorting capitulation extremes)
    sell_rsi_min: float = 28.0
    sell_rsi_max: float = 50.0
    buy_rsi_min: float = 48.0
    buy_rsi_max: float = 72.0

    # Hard Swing reliability guardrails (v4.0)
    max_swing_1d_jump_pct: float = 6.0     # Block chasing single-day news spikes (> +6% 1D)
    max_swing_vwap_z: float = 2.2          # Block extreme VWAP overextension
    max_entry_gap_pct: float = 1.5         # Cancel next-day entry if 09:15 open gaps > 1.5% past entry
    max_target_gap_consumed: float = 0.40  # Cancel if open gap already consumes > 40% of target distance
    max_open_swing_positions: int = 5      # Portfolio-level cap on concurrent open swing trades
    max_swing_hold_days: int = 15          # Time-stop for flat/stalled swing trades
    fno_margin_pct: float = 22.0           # Conservative NSE SPAN + exposure margin % for F&O shorts

    # Gate B graded warning thresholds (avoid alert fatigue on 1 minor warn!)
    review_warn_ratio_threshold: float = 0.25
    min_tracker_sample_size: int = 30  # Warn when closed signal sample < 30
    min_universe_coverage_ratio: float = 0.60


@dataclass
class PipelineConfig:
    """Top-level configuration container."""

    db: DatabaseConfig = field(default_factory=DatabaseConfig)
    scraping: ScrapingConfig = field(default_factory=ScrapingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    holidays_file: Path = NSE_HOLIDAYS_JSON
    flags_csv: Path = INDIA_FLAGS_CSV
    event_calendar_file: Path = EVENT_CALENDAR_JSON
    ipo_csv: Path = IPO_WATCHLIST_CSV
    pledge_csv: Path | None = None
    surveillance_csv: Path | None = None
    report_dir: Path = REPORT_DIR
    chart_dir: Path = CHART_DIR
    cache_dir: Path = CACHE_DIR
    checkpoint_dir: Path = CHECKPOINT_DIR
    log_dir: Path = LOG_DIR
    alert_webhook_url: str = field(default_factory=lambda: os.getenv("ALERT_WEBHOOK_URL", ""))

    def ensure_dirs(self) -> None:
        for path in (
            DATA_DIR,
            self.report_dir,
            self.chart_dir,
            self.cache_dir,
            self.checkpoint_dir,
            self.log_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.scoring.master.validate()
        self.scoring.intraday.validate()
        self.scoring.swing.validate()
        self.scoring.long_term.validate()
