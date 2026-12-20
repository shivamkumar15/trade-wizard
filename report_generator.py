"""Phase 5: Automated Markdown & Auto-Escaped HTML Executive Research Report Generator (v2.0).

Security upgrade: Uses `jinja2.Environment(autoescape=select_autoescape(["html", "xml"]))`
so scraped news headlines, company names, and commentary are strictly HTML-escaped against XSS,
and validates every external URL through `sanitize_http_url()`.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, Undefined, select_autoescape

from analyzer import MarketRegime
from audit_gate import FinalAuditSummary
from config import PipelineConfig
from nse_calendar import MarketSessionInfo
from scrapers.normalize import is_valid_number, sanitize_http_url

logger = logging.getLogger(__name__)


def _fmt_num(val: Any, decimals: int = 1, prefix: str = "", suffix: str = "") -> str:
    if isinstance(val, Undefined) or not is_valid_number(val):
        return "—"
    return f"{prefix}{float(val):,.{decimals}f}{suffix}"


def _encode_png_b64(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
    except Exception:
        return None


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="refresh" content="60">
<title>Marc 5 v3.1 — India & US Equity Research — {{ run_date }}</title>
<style>
:root {
    --bg: #f9fafb; --card: #ffffff; --ink: #111827; --muted: #6b7280;
    --line: #e5e7eb; --line-strong: #d1d5db; --accent: #2563eb; --accent-bg: #eff6ff;
    --green: #047857; --green-bg: #ecfdf5; --green-line: #a7f3d0;
    --red: #b91c1c; --red-bg: #fef2f2; --red-line: #fecaca;
    --amber: #b45309; --amber-bg: #fffbeb; --amber-line: #fde68a;
    --blue: #1d4ed8; --blue-bg: #eff6ff; --blue-line: #bfdbfe;
    --purple: #6d28d9; --purple-bg: #f5f3ff; --purple-line: #ddd6fe;
    --radius: 8px;
    --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; scroll-behavior: smooth; }
  @media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 400 14px/1.55 var(--font); -webkit-font-smoothing: antialiased; }
  .layout { display: grid; grid-template-columns: 232px minmax(0, 1fr); align-items: start;
            max-width: 1480px; margin: 0 auto; }
  .sidebar { position: sticky; top: 0; height: 100vh; overflow-y: auto; background: var(--card);
             border-right: 1px solid var(--line); padding: 18px 14px;
             display: flex; flex-direction: column; gap: 16px; }
  .brand { display: flex; align-items: center; gap: 9px; font-weight: 700; font-size: 15px; letter-spacing: -0.01em; }
  .brand-mark { background: var(--ink); color: #fff; border-radius: 6px; padding: 3px 7px; font-size: 12px; font-weight: 700; }
  .side-sub { color: var(--muted); font-size: 12.5px; margin-top: -10px; }
  .side-nav { display: flex; flex-direction: column; gap: 2px; }
  .side-nav a { padding: 7px 10px; border-radius: 6px; color: var(--muted); font-size: 12.5px;
                font-weight: 600; text-decoration: none; white-space: nowrap; }
  .side-nav a:hover { background: #f3f4f6; color: var(--ink); }
  .side-nav a.active { background: var(--accent-bg); color: var(--accent); }
  .side-status { border-top: 1px solid var(--line); padding-top: 14px; display: flex; flex-direction: column; gap: 8px; }
  .side-h { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }
  .side-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12px; color: var(--muted); }
  .side-row strong { color: var(--ink); font-weight: 600; text-align: right; }
  .side-row > .badge { white-space: normal; justify-content: flex-end; text-align: right; }
  .side-foot { margin-top: auto; color: var(--muted); font-size: 11.5px; line-height: 1.5; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 0 20px 64px; }
  .main { max-width: none; margin: 0; padding: 0 28px 64px; min-width: 0; }
  .pagehead { padding: 22px 0 6px; }
  .pagehead h1 { margin: 0; font-size: 22px; font-weight: 650; letter-spacing: -0.02em; }
  .pagehead .sub { margin-top: 5px; color: var(--muted); font-size: 12.5px; }
  .pagehead .sub strong { color: var(--ink); font-weight: 600; }
  .demo-banner { background: var(--amber-bg); color: var(--amber); border: 1px solid var(--amber-line);
                 border-left: 3px solid #d97706; padding: 10px 14px; border-radius: 6px;
                 margin-bottom: 16px; font-size: 12.5px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 16px; }
  .grid-4[id], h2[id] { scroll-margin-top: 18px; }
  .kpi { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); padding: 14px 16px; }
  .kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }
  .kpi .val { font-size: clamp(17px, 2vw, 21px); font-weight: 650; letter-spacing: -0.02em; margin-top: 6px; }
  .kpi .hint { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .progress { height: 6px; border-radius: 3px; background: var(--line); overflow: hidden; margin-top: 10px; }
  .progress span { display: block; height: 100%; background: var(--accent); }
  .segbar { display: flex; height: 6px; border-radius: 3px; overflow: hidden; background: var(--line); margin-top: 10px; }
  .segbar span { display: block; height: 100%; }
  .seg-pass { background: #059669; } .seg-note { background: #3b82f6; } .seg-warn { background: #d97706; }
  .seg-fail { background: #dc2626; } .seg-nc { background: #d1d5db; }
  .banner { border: 1px solid var(--line); border-left: 3px solid var(--line-strong); background: var(--card);
            border-radius: 6px; padding: 12px 16px; margin-bottom: 16px; font-size: 13px; }
  .banner.PASS, .banner.PASSED { border-left-color: #059669; }
  .banner.PASSED_WITH_MINOR_NOTES { border-left-color: #2563eb; }
  .banner.REVIEW_REQUIRED { border-left-color: #d97706; }
  .banner.FAILED_AUDIT { border-left-color: #dc2626; }
  .regime-bar { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; justify-content: space-between;
                background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
                padding: 12px 16px; margin-bottom: 16px; font-size: 13px; }
  h2 { font-size: 15px; font-weight: 650; letter-spacing: -0.01em; margin: 32px 0 12px;
       padding-bottom: 8px; border-bottom: 1px solid var(--line); }
  h3 { font-size: 13.5px; font-weight: 650; margin: 0 0 10px; }
  .section-note { color: var(--muted); font-size: 12.5px; margin: -4px 0 12px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
          padding: 16px; margin-bottom: 14px; overflow-x: auto; }
  .card-tools { margin-bottom: 10px; }
  .filter { width: 100%; max-width: 320px; padding: 7px 10px; border: 1px solid var(--line-strong);
            border-radius: 6px; font: 400 12.5px var(--font); color: var(--ink); background: #fff; }
  .filter:focus { border-color: var(--accent); outline: none; box-shadow: 0 0 0 3px var(--accent-bg); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th { text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600;
       color: var(--muted); padding: 8px 10px; border-bottom: 1px solid var(--line-strong); white-space: nowrap; }
  td { padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
  tbody tr:last-child td { border-bottom: none; }
  tr:hover td { background: #fafafa; }
  h2#leaderboard ~ .card tbody tr:first-child td { background: var(--accent-bg); }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .scorebar { height: 4px; background: var(--line); border-radius: 2px; margin-top: 4px; overflow: hidden; min-width: 56px; }
  .scorebar span { display: block; height: 100%; background: var(--accent); border-radius: 2px; }
  .badge { display: inline-flex; align-items: center; padding: 1px 8px; border: 1px solid transparent;
           border-radius: 999px; font-size: 11px; font-weight: 600; line-height: 1.6; white-space: nowrap; }
  .b-green { background: var(--green-bg); color: var(--green); border-color: var(--green-line); }
  .b-red { background: var(--red-bg); color: var(--red); border-color: var(--red-line); }
  .b-amber { background: var(--amber-bg); color: var(--amber); border-color: var(--amber-line); }
  .b-blue { background: var(--blue-bg); color: var(--blue); border-color: var(--blue-line); }
  .b-purple { background: var(--purple-bg); color: var(--purple); border-color: var(--purple-line); }
  .b-gray { background: #f3f4f6; color: #374151; border-color: var(--line); }
  a.badge { text-decoration: none; }
  a.badge:hover { text-decoration: none; filter: brightness(0.98); }
  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; }
  .empty-state { padding: 18px; text-align: center; color: var(--muted); background: #fcfcfc;
                 border: 1px dashed var(--line-strong); border-radius: 6px; font-size: 12.5px; }
  .chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; }
  .chart-card img { width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--line); margin-top: 8px; }
  .tabs { display: flex; gap: 2px; margin-bottom: 14px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
  .tab-btn { background: none; border: none; border-bottom: 2px solid transparent; margin-bottom: -1px;
             padding: 8px 12px; cursor: pointer; font: 600 12.5px var(--font); color: var(--muted); }
  .tab-btn:hover { color: var(--ink); }
  .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .market-tabs { display: flex; gap: 4px; margin: 14px 0 20px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
  .market-tab-btn { background: none; border: none; border-bottom: 2px solid transparent; margin-bottom: -1px;
                    padding: 10px 14px; cursor: pointer; font: 600 13px var(--font); color: var(--muted);
                    display: inline-flex; align-items: center; gap: 8px; }
  .market-tab-btn:hover { color: var(--ink); }
  .market-tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
  .market-panel { display: none; }
  .market-panel.active { display: block; }
  .pro-strip { background: #fafafa; border: 1px solid var(--line); border-radius: 6px; padding: 9px 12px;
               margin-top: 10px; font-size: 11.5px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px 14px; }
  .cadence-note { color: var(--muted); font-size: 12.5px; padding: 0 2px 16px; }
  .deep-card { background: var(--card); border: 1px solid var(--line); border-left: 3px solid var(--line-strong);
               border-radius: var(--radius); padding: 16px 18px; margin-bottom: 12px; }
  .deep-card .meta-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; margin: 12px 0; }
  .deep-card .meta-row > span { background: #fafafa; border: 1px solid var(--line); border-radius: 6px; padding: 6px 9px; }
  .deep-card .pro-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 6px; }
  .meta-row { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12px; color: var(--muted); margin: 10px 0; }
  .news-list { margin: 6px 0 0 18px; padding: 0; font-size: 12px; }
  details.collapse { border: 1px solid var(--line); border-radius: var(--radius); background: var(--card);
                     padding: 0 16px; margin-bottom: 14px; }
  details.collapse summary { cursor: pointer; padding: 12px 0; font-weight: 650; font-size: 13.5px; list-style: none; }
  details.collapse summary::-webkit-details-marker { display: none; }
  details.collapse summary::after { content: "▾"; float: right; color: var(--muted); transition: transform 0.15s ease; }
  details.collapse[open] summary::after { transform: rotate(180deg); }
  details.collapse .banner { margin-bottom: 12px; }
  .disclaimer { border-top: 1px solid var(--line); margin-top: 40px; padding-top: 16px;
                font-size: 12px; line-height: 1.65; color: var(--muted); }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  button:focus-visible, a:focus-visible, .filter:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  @media (max-width: 900px) {
    .layout { grid-template-columns: 1fr; }
    .sidebar { position: static; height: auto; border-right: none; border-bottom: 1px solid var(--line);
               padding: 12px 14px; gap: 10px; }
    .side-nav { flex-direction: row; overflow-x: auto; padding-bottom: 2px; }
    .side-status, .side-foot { display: none; }
    .side-sub { margin-top: -4px; }
    .main { padding: 0 14px 48px; }
  }
  @media (max-width: 640px) {
    .pagehead h1 { font-size: 19px; }
    .two-col, .chart-grid { grid-template-columns: 1fr; }
    .card { padding: 12px; }
  }
  @media print {
    .sidebar, .market-tabs, .tabs, .card-tools { display: none; }
    .layout { display: block; }
    .tab-panel, .market-panel { display: block !important; }
    body { background: #fff; }
    .card, .kpi, .deep-card { break-inside: avoid; }
  }
</style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="brand"><span class="brand-mark">M5</span><span>Marc 5</span></div>
    <div class="side-sub">India &amp; US Equity Research</div>
    <nav class="topnav side-nav" aria-label="Report sections">
      <a href="#top" data-spy onclick="goIndia()">Overview</a>
      <a href="#leaderboard" data-spy onclick="goIndia()">Leaderboard</a>
      <a href="#setups" data-spy onclick="goIndia()">Trade Setups</a>
      <a href="#signals" data-spy onclick="goIndia()">All Signals</a>
      <a href="#scoreboard" data-spy onclick="goIndia()">Scoreboard</a>
      <a href="#charts" data-spy onclick="goIndia()">Charts</a>
      <a href="#deepdives" data-spy onclick="goIndia()">Deep Dives</a>
      {% if portfolio and portfolio.positions %}<a href="#portfolio" data-spy onclick="goIndia()">Portfolio</a>{% endif %}
      <a href="#exceptions" data-spy onclick="goIndia()">Exceptions</a>
      <a href="#audit" data-spy onclick="goIndia()">Audit</a>
    </nav>
    <div class="side-status">
      <div class="side-h">Session</div>
      <div class="side-row"><span>Run date</span><strong>{{ run_date }}</strong></div>
      <div class="side-row"><span>Anchor</span><strong>{{ session.expected_ohlcv_date.isoformat() }}</strong></div>
      <div class="side-row"><span>Mode</span><span class="badge {% if is_demo %}b-amber{% else %}b-green{% endif %}">{{ mode_label }}</span></div>
      <div class="side-row"><span>Generated</span><strong>{{ session.timestamp_ist }} IST</strong></div>
      <div class="side-row"><span>Auto-refresh</span><strong>60s</strong></div>
    </div>
    <div class="side-status">
      <div class="side-h">Status</div>
      <div class="side-row"><span>Gate B</span><a class="badge {% if audit_summary.overall_status in ('PASS', 'PASSED') %}b-green{% elif audit_summary.overall_status == 'FAILED_AUDIT' %}b-red{% elif audit_summary.overall_status == 'REVIEW_REQUIRED' %}b-amber{% else %}b-blue{% endif %}" href="#audit" onclick="goIndia()">{{ audit_summary.overall_status.replace('_', ' ') }}</a></div>
      <div class="side-row"><span>Regime</span><span class="badge {% if regime.label == 'RISK_ON_BULL' %}b-green{% elif regime.label == 'RISK_OFF_BEAR' %}b-red{% else %}b-amber{% endif %}">{{ regime.label.replace('_', ' ') }}</span></div>
      <div class="side-row"><span>Coverage</span><strong>{{ active_count }} / {{ requested_count }}</strong></div>
    </div>
    <div class="side-foot">Research only — not investment advice. Data as of the anchor session above.</div>
  </aside>
  <main class="wrap main">

  <div class="pagehead">
    <h1>India &amp; US Equity Research</h1>
    <div class="sub">
      Anchor NSE session: <strong>{{ session.expected_ohlcv_date.isoformat() }}</strong> ·
      {{ session.session_label }} · Generated <strong>{{ session.timestamp_ist }}</strong> ({{ session_timing }})
    </div>
  </div>

  <div class="market-tabs" role="tablist" aria-label="Market Selector">
    <button class="market-tab-btn active" onclick="showMarketTab('market-india', this)">
      India · NSE/BSE <span class="badge b-blue">{{ active_count }} active</span>
    </button>
    {% if us_market and us_market.enabled %}
    <button class="market-tab-btn" onclick="showMarketTab('market-us', this)">
      US · NYSE/NASDAQ
      <span class="badge {% if us_market.timeline.status == 'REGULAR_OPEN' %}b-green{% elif us_market.timeline.status in ('PRE_MARKET','AFTER_HOURS') %}b-amber{% else %}b-gray{% endif %}">
        {{ us_market.timeline.status_label }}
      </span>
    </button>
    {% endif %}
  </div>

  <div id="market-india" class="market-panel active">

  {% if is_demo %}
  <div class="demo-banner">
    SYNTHETIC DEMO MODE ACTIVE — All symbols (`SAMPLE_*`), fundamentals, prices, and historical signal outcomes below are 100% fictional test fixtures. Never confuse demo data with live NSE/BSE quotes.
  </div>
  {% endif %}
  {% if session_timing == 'PRE_MARKET' and not is_demo %}
  <div class="banner REVIEW_REQUIRED" style="font-size:12.5px;">
    <strong>PRE-MARKET SNAPSHOT — STALE AFTER 09:15 IST OPEN:</strong>
    Intraday setups and <code>gap_pct</code> reflect the prior completed session ({{ session.expected_ohlcv_date.isoformat() }}).
    Verify opening auction gap, live quotes, and F&amp;O ban status after 09:15 IST before acting.
  </div>
  {% endif %}
  {% if replay_lookahead_warning %}
  <div class="banner FAILED_AUDIT" style="font-size:12.5px;">
    <strong>HISTORICAL REPLAY LOOK-AHEAD WARNING:</strong>
    <code>--allow-replay-lookahead</code> was passed without dated historical fundamental snapshots for {{ run_date }}.
    OHLCV bars are sliced &lt;= {{ session.expected_ohlcv_date.isoformat() }}, but fundamentals reflect later filings — do NOT treat as a clean backtest.
  </div>
  {% endif %}
  {% if failed_tickers %}
  <div class="banner REVIEW_REQUIRED" style="font-size:12.5px;">
    <strong>MISSING / FAILED TICKERS ({{ failed_tickers | length }}):</strong>
    {{ failed_tickers | join(', ') }} — excluded from rankings due to upstream fetch failure.
  </div>
  {% endif %}

  <div class="grid-4" id="top">
    <div class="kpi">
      <div class="lbl">Universe Coverage</div>
      <div class="val">{{ active_count }} / {{ requested_count }}</div>
      <div class="progress"><span style="width:{{ (active_count * 100 / requested_count) if requested_count else 0 }}%"></span></div>
      <div class="hint">{{ disqualified_count }} disqualified · {{ quarantined_count }} quarantined · {{ failed_count }} ingest fail</div>
    </div>
    <div class="kpi">
      <div class="lbl">Gate B · 8 checks</div>
      <div class="val">{{ audit_summary.overall_status.replace('_', ' ') }}</div>
      <div class="hint">{{ audit_summary.passed_count }} pass · {{ audit_summary.note_count }} note · {{ audit_summary.not_checked_count }} not checked · {{ audit_summary.warn_count }} warn · {{ audit_summary.fail_count }} fail</div>
      <div class="segbar"><span class="seg-pass" style="width:{{ audit_summary.passed_count * 12.5 }}%"></span><span class="seg-note" style="width:{{ audit_summary.note_count * 12.5 }}%"></span><span class="seg-warn" style="width:{{ audit_summary.warn_count * 12.5 }}%"></span><span class="seg-fail" style="width:{{ audit_summary.fail_count * 12.5 }}%"></span><span class="seg-nc" style="width:{{ audit_summary.not_checked_count * 12.5 }}%"></span></div>
    </div>
    <div class="kpi">
      <div class="lbl">Chart mode</div>
      <div class="val">{{ chart_mode | title }}</div>
      <div class="hint">{{ chart_cards | length }} chart(s) reviewed · {% if chart_mode == 'advisory' %}0 pt rank distortion{% else %}uniformly scored{% endif %}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Signal tracker</div>
      <div class="val">{% if outcome_summary.total > 0 %}{{ outcome_summary.hit_rate_pct or '—' }}%{% else %}No History{% endif %}</div>
      <div class="hint">{% if outcome_summary.total > 0 %}{{ outcome_summary.closed }} closed / {{ outcome_summary.total }} prior signals · PF {{ outcome_summary.profit_factor or '—' }}{% else %}Builds automatically across live runs{% endif %}</div>
    </div>
  </div>

  <div class="regime-bar">
    <div>
      <strong>Market Regime:</strong>
      <span class="badge {% if regime.label == 'RISK_ON_BULL' %}b-green{% elif regime.label == 'RISK_OFF_BEAR' %}b-red{% else %}b-amber{% endif %}">
        {{ regime.label.replace('_', ' ') }}
      </span>
      &nbsp;<span style="color:#475569;font-size:12.5px;">{{ regime.note }}</span>
    </div>
    <div style="font-size:12px;color:#334155;">
      NIFTY 50: <strong>{{ fmt_num(regime.nifty_close, 1) }}</strong>
      (50 SMA {{ fmt_num(regime.nifty_sma50, 1) }} / 200 SMA {{ fmt_num(regime.nifty_sma200, 1) }}) ·
      VIX: <strong>{{ fmt_num(regime.vix, 2) }}</strong> ·
      Size Mult: <strong>{{ "%.2fx"|format(regime.size_multiplier) }}</strong>
    </div>
  </div>

  <div class="cadence-note">
    <strong>Refresh:</strong> Scheduled post-close (16:30 IST) via GitHub Actions, plus on-demand runs.
    For live polling: <code>python3 main.py --loop-seconds 60</code>. True 1-second ticks need a broker WebSocket feed.
  </div>

  <h2 id="leaderboard">1. Leaderboard — Top {{ top_master | length }} · max {{ max_per_sector }} per sector</h2>
  <div class="card">
    <div class="card-tools"><input type="search" class="filter" placeholder="Filter tickers…" aria-label="Filter table rows" oninput="filterRows(this)"></div>
    <table>
      <thead>
        <tr>
          <th>Div #</th><th>Raw #</th><th>Ticker</th><th>Sector / Bucket</th>
          <th class="num">CMP (₹)</th><th>Price Date</th>
          <th class="num">Fund</th><th class="num">Val</th><th class="num">Tech</th>
          <th class="num">Shrink</th><th class="num">Composite</th>
          <th>Valuation</th><th>Pledge</th><th>Flags / Bias</th>
        </tr>
      </thead>
      <tbody>
      {% for m in top_master %}
        <tr>
          <td><strong>{{ m.diversified_rank }}</strong></td>
          <td>{{ m.final_rank }}</td>
          <td><strong>{{ m.ticker }}</strong><br><span style="font-size:11px;color:#64748b;">{{ m.company_name }}</span></td>
          <td>{{ m.sector }}<br><span class="badge b-gray">{{ m.fin_type }}</span>{% if m.sector_rank %} <span style="font-size:10.5px;color:#475569;">#{{ m.sector_rank }}/{{ m.sector_peer_count }}</span>{% endif %}</td>
          <td class="num">{{ fmt_num(m.cmp, 2) }}</td>
          <td>{{ m.latest_price_date }}</td>
          <td class="num">{{ fmt_num(m.fundamental_score, 1) }}</td>
          <td class="num">{{ fmt_num(m.valuation_score, 1) }}</td>
          <td class="num">{{ fmt_num(m.technical_score, 1) }}</td>
          <td class="num">{{ "%.2fx"|format(m.shrink_factor) }}</td>
          <td class="num"><strong>{{ fmt_num(m.composite_score, 2) }}</strong><div class="scorebar"><span style="width:{{ m.composite_score }}%"></span></div></td>
          <td>
            <span class="badge {% if m.valuation_status == 'Undervalued' %}b-green{% elif m.valuation_status == 'Overvalued' %}b-red{% else %}b-blue{% endif %}">
              {{ m.valuation_status }}
            </span>
          </td>
          <td>
            <span class="badge {% if m.pledge_status == 'VERIFIED_LOW' %}b-green{% elif m.pledge_status == 'UNKNOWN' %}b-amber{% else %}b-red{% endif %}">
              {{ m.pledge_status.replace('VERIFIED_','') }}
            </span>
          </td>
          <td>
            <span class="badge {% if m.trade_bias == 'BUY' %}b-green{% elif m.trade_bias == 'AVOID' %}b-red{% else %}b-gray{% endif %}">{{ m.trade_bias }}</span>
            {% if m.surveillance_flag != 'NONE' %}<br><span class="badge b-red">{{ m.surveillance_flag }}</span>{% endif %}
            {% if m.event_risk_flag %}<br><span class="badge b-purple">{{ m.event_risk_flag }}</span>{% endif %}
          </td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>

  <h2 id="setups">2. Trade Setups — Buy / Sell</h2>
  <p class="section-note">Net R:R after round-trip costs. Empty means nothing passed the filters — lists are never backfilled.</p>
  <div class="two-col">
    <div class="card">
      <h3>Intraday — BUY Bias ({{ intraday_buy | length }} setup{{ '' if intraday_buy|length == 1 else 's' }})</h3>
      {% if intraday_buy %}
      <table>
        <thead><tr><th>Ticker</th><th class="num">Score</th><th class="num">Entry</th><th class="num">SL</th><th class="num">Target</th><th class="num">Net R:R</th><th class="num">Qty/₹1L</th></tr></thead>
        <tbody>
        {% for x in intraday_buy %}
          <tr>
            <td><strong>{{ x.ticker }}</strong>{% if x.event_risk_flag %}<br><span class="badge b-purple">{{ x.event_risk_flag }}</span>{% endif %}</td>
            <td class="num">{{ fmt_num(x.score, 1) }}</td>
            <td class="num">{{ fmt_num(x.entry_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.stop_loss_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.target_ref, 2) }}</td>
            <td class="num"><strong>{{ fmt_num(x.net_risk_reward, 2, suffix='x') }}</strong></td>
            <td class="num">{{ x.qty_per_1l }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      {% else %}
      <div class="empty-state">No qualifying setup today — nothing cleared the regime, RSI, and net R:R filters (after {{ cost_intra }}% costs).</div>
      {% endif %}
    </div>

    <div class="card">
      <h3>Intraday — SELL Bias ({{ intraday_sell | length }} setup{{ '' if intraday_sell|length == 1 else 's' }})</h3>
      {% if intraday_sell %}
      <table>
        <thead><tr><th>Ticker</th><th class="num">Score</th><th class="num">Entry</th><th class="num">SL</th><th class="num">Target</th><th class="num">Net R:R</th><th class="num">Qty/₹1L</th></tr></thead>
        <tbody>
        {% for x in intraday_sell %}
          <tr>
            <td><strong>{{ x.ticker }}</strong><br><span style="font-size:10.5px;color:#64748b;">{{ x.fno_note }}</span></td>
            <td class="num">{{ fmt_num(x.score, 1) }}</td>
            <td class="num">{{ fmt_num(x.entry_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.stop_loss_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.target_ref, 2) }}</td>
            <td class="num"><strong>{{ fmt_num(x.net_risk_reward, 2, suffix='x') }}</strong></td>
            <td class="num">{{ x.qty_per_1l }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      {% else %}
      <div class="empty-state">No qualifying setup today — nothing met the bearish trend, RSI floor, and net R:R filters.</div>
      {% endif %}
    </div>

    <div class="card">
      <h3>Swing — BUY Bias ({{ swing_buy | length }} setup{{ '' if swing_buy|length == 1 else 's' }})</h3>
      {% if swing_buy %}
      <table>
        <thead><tr><th>Ticker</th><th class="num">Score</th><th class="num">Entry</th><th class="num">SL</th><th class="num">Target</th><th class="num">Net R:R</th><th class="num">Qty/₹1L</th></tr></thead>
        <tbody>
        {% for x in swing_buy %}
          <tr>
            <td><strong>{{ x.ticker }}</strong>{% if x.event_risk_flag %}<br><span class="badge b-purple">{{ x.event_risk_flag }}</span>{% endif %}</td>
            <td class="num">{{ fmt_num(x.score, 1) }}</td>
            <td class="num">{{ fmt_num(x.entry_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.stop_loss_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.target_ref, 2) }}</td>
            <td class="num"><strong>{{ fmt_num(x.net_risk_reward, 2, suffix='x') }}</strong></td>
            <td class="num">{{ x.qty_per_1l }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      {% else %}
      <div class="empty-state">No qualifying setup today — wait for stronger trend alignment (after {{ cost_swing }}% delivery costs).</div>
      {% endif %}
    </div>

    <div class="card">
      <h3>Swing — SELL / Exit Bias ({{ swing_sell | length }} setup{{ '' if swing_sell|length == 1 else 's' }})</h3>
      {% if swing_sell %}
      <table>
        <thead><tr><th>Ticker</th><th>F&amp;O Status</th><th class="num">Entry</th><th class="num">SL</th><th class="num">Target</th><th class="num">Net R:R</th><th class="num">Qty/₹1L</th></tr></thead>
        <tbody>
        {% for x in swing_sell %}
          <tr>
            <td><strong>{{ x.ticker }}</strong></td>
            <td><span class="badge {% if x.fno_note == 'F&O Eligible' %}b-blue{% else %}b-amber{% endif %}">{{ x.fno_note }}</span></td>
            <td class="num">{{ fmt_num(x.entry_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.stop_loss_ref, 2) }}</td>
            <td class="num">{{ fmt_num(x.target_ref, 2) }}</td>
            <td class="num"><strong>{{ fmt_num(x.net_risk_reward, 2, suffix='x') }}</strong></td>
            <td class="num">{{ x.qty_per_1l }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      {% else %}
      <div class="empty-state">No qualifying setup today — nothing met the bearish trend, RSI, and net R:R filters.</div>
      {% endif %}
    </div>
  </div>

  <h2 id="signals">3. All Signals by Horizon</h2>
  <p class="section-note">WATCH / HOLD rows show — for SL and Target.</p>
  <div class="card">
    <div class="card-tools"><input type="search" class="filter" placeholder="Filter tickers…" aria-label="Filter table rows" oninput="filterRows(this)"></div>
    <div class="tabs">
      <button class="tab-btn active" onclick="showTab('tab-intra', this)">Intraday MIS ({{ intraday_all | length }})</button>
      <button class="tab-btn" onclick="showTab('tab-swing', this)">Swing Multi-Day ({{ swing_all | length }})</button>
      <button class="tab-btn" onclick="showTab('tab-lt', this)">Long-Term Investing ({{ lt_all | length }})</button>
    </div>

    {% for tid, rows, active in [('tab-intra', intraday_all, true), ('tab-swing', swing_all, false), ('tab-lt', lt_all, false)] %}
    <div id="{{ tid }}" class="tab-panel {% if active %}active{% endif %}">
      <table>
        <thead>
          <tr>
            <th>#</th><th>Ticker</th><th>Signal</th><th class="num">Score</th>
            <th class="num">Entry</th><th class="num">SL</th><th class="num">Target</th>
            <th class="num">Gross R:R</th><th class="num">Net R:R</th><th>Rationale</th>
          </tr>
        </thead>
        <tbody>
        {% for h in rows %}
          <tr>
            <td>{{ h.rank }}</td>
            <td><strong>{{ h.ticker }}</strong>{% if h.fno_note %}<br><span style="font-size:10.5px;color:#64748b;">{{ h.fno_note }}</span>{% endif %}</td>
            <td>
              <span class="badge {% if h.signal in ('BUY_BIAS','ACCUMULATE') %}b-green{% elif h.signal in ('SELL_BIAS','AVOID') %}b-red{% else %}b-gray{% endif %}">
                {{ h.signal.replace('_BIAS','') }}
              </span>
            </td>
            <td class="num">{{ fmt_num(h.score, 1) }}</td>
            <td class="num">{{ fmt_num(h.entry_ref, 2) }}</td>
            <td class="num">{{ fmt_num(h.stop_loss_ref, 2) }}</td>
            <td class="num">{{ fmt_num(h.target_ref, 2) }}</td>
            <td class="num">{{ fmt_num(h.gross_risk_reward, 2, suffix='x') }}</td>
            <td class="num">{{ fmt_num(h.net_risk_reward, 2, suffix='x') }}</td>
            <td style="font-size:11.5px;color:#334155;">{{ h.rationale }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
    </div>
    {% endfor %}
  </div>

  <h2 id="scoreboard">4. Signal Scoreboard — Net of Costs</h2>
  <div class="card">
    <div class="card-tools"><input type="search" class="filter" placeholder="Filter tickers…" aria-label="Filter table rows" oninput="filterRows(this)"></div>
    {% if is_demo %}
    <div style="background:#fef3c7;border:1px solid #d97706;color:#78350f;padding:7px 12px;border-radius:6px;font-size:12px;font-weight:700;margin-bottom:8px;">
      SYNTHETIC DEMO SCOREBOARD — Seeded fictional trades for pipeline verification ONLY. Not real historical performance.
    </div>
    {% endif %}
    {% if outcome_summary.sample_size_warning %}
    <div style="background:#eff6ff;border:1px solid #3b82f6;color:#1e3a8a;padding:6px 12px;border-radius:6px;font-size:11.5px;margin-bottom:8px;">
      <strong>Sample-Size Caveat:</strong> {{ outcome_summary.sample_size_warning }}
    </div>
    {% endif %}
    {% if outcome_summary.total > 0 %}
    <div class="meta-row">
      <span>Evaluated Signals: <strong>{{ outcome_summary.total }}</strong> ({{ outcome_summary.closed }} closed, {{ outcome_summary.open }} open)</span>
      <span>Target Hits: <strong>{{ outcome_summary.target_hits }}</strong></span>
      <span>Stop Hits: <strong>{{ outcome_summary.stop_hits }}</strong></span>
      <span>Hit Rate: <strong>{{ outcome_summary.hit_rate_pct }}%</strong></span>
      <span>Avg 5D Ret: <strong>{{ fmt_num(outcome_summary.avg_ret_5d_pct, 2, suffix='%') }}</strong> (Alpha {{ fmt_num(outcome_summary.avg_alpha_5d_pct, 2, suffix='%') }})</span>
      <span>Avg 20D Ret: <strong>{{ fmt_num(outcome_summary.avg_ret_20d_pct, 2, suffix='%') }}</strong> (Alpha {{ fmt_num(outcome_summary.avg_alpha_20d_pct, 2, suffix='%') }})</span>
      <span>Avg R: <strong>{{ fmt_num(outcome_summary.avg_r_mult, 2, suffix='R') }}</strong></span>
      <span>Profit Factor: <strong>{{ fmt_num(outcome_summary.profit_factor, 2) }}</strong></span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Signal Date</th><th>Horizon</th><th>Ticker</th><th>Signal</th>
          <th class="num">Entry (₹)</th><th class="num">SL (₹)</th><th class="num">Target (₹)</th>
          <th class="num">1D %</th><th class="num">5D %</th><th class="num">20D %</th>
          <th class="num">20D Alpha</th><th>Barrier Outcome</th><th class="num">R-Mult</th>
        </tr>
      </thead>
      <tbody>
      {% for o in outcome_rows %}
        <tr>
          <td>{{ o.signal_date }}</td>
          <td>{{ o.horizon }}</td>
          <td><strong>{{ o.ticker }}</strong></td>
          <td><span class="badge {% if o.signal == 'BUY_BIAS' %}b-green{% else %}b-red{% endif %}">{{ o.signal.replace('_BIAS','') }}</span></td>
          <td class="num">{{ fmt_num(o.entry_price, 2) }}</td>
          <td class="num">{{ fmt_num(o.stop_loss_ref, 2) }}</td>
          <td class="num">{{ fmt_num(o.target_ref, 2) }}</td>
          <td class="num">{{ fmt_num(o.ret_1d_pct, 2, suffix='%') }}</td>
          <td class="num">{{ fmt_num(o.ret_5d_pct, 2, suffix='%') }}</td>
          <td class="num">{{ fmt_num(o.ret_20d_pct, 2, suffix='%') }}</td>
          <td class="num">{{ fmt_num(o.alpha_20d_pct, 2, suffix='%') }}</td>
          <td>
            <span class="badge {% if o.barrier_outcome in ('TARGET_HIT','EXPIRED_PROFIT') %}b-green{% elif o.barrier_outcome == 'OPEN' %}b-blue{% else %}b-red{% endif %}">
              {{ o.barrier_outcome.replace('_', ' ') }}{% if o.days_to_outcome %} ({{ o.days_to_outcome }}d){% endif %}
            </span>
          </td>
          <td class="num">{{ fmt_num(o.realized_r_mult, 2, suffix='R') }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
    <div style="font-size:11.5px;color:#64748b;margin-top:6px;">
      Split-normalized, next-bar OPEN entry, net of round-trip costs (Intraday 1-bar expiry, Swing up to 20 bars). Entry-day open gaps past SL/Target are SKIPPED; Day 2+ overnight gap-through stops fill at the worse opening price. Equal-weight universe 20D baseline avg: {{ fmt_num(outcome_summary.avg_eqw_ret_20d_pct, 2, suffix="%") }}.
    </div>
    {% else %}
    <div class="empty-state">No historical prior-date signals recorded yet. Re-run on subsequent sessions to accumulate live out-of-sample hit rates, Nifty alpha, and R-multiples.</div>
    {% endif %}
  </div>

  <h2 id="charts">5. Chart Analysis — {{ chart_mode | upper }} mode</h2>
  <div class="chart-grid">
    {% for ch in chart_cards %}
    <div class="card chart-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div>
          <strong>#{{ ch.prelim_rank }} {{ ch.ticker }}</strong>
          <span class="badge {% if ch.is_intraday_fallback %}b-amber{% else %}b-blue{% endif %}">{{ ch.bar_interval }}</span>
          <span class="badge b-gray">{% if ch.applied_to_score %}Scored {{ "%+.1f"|format(ch.confidence_adj) }} pts{% else %}Advisory Only{% endif %}</span>
        </div>
        <span class="badge {% if ch.verdict == 'CONFIRMED_BULLISH' %}b-green{% elif ch.verdict == 'BEARISH_WARNING' %}b-red{% else %}b-amber{% endif %}">
          {{ ch.verdict.replace('_', ' ') }}
        </span>
      </div>
      <div style="font-size:12px;color:#334155;margin-top:6px;">{{ ch.summary_text }}</div>
      {% if ch.llm_commentary %}
      <div style="font-size:11.5px;color:#1e3a8a;background:#eff6ff;padding:6px 9px;border-radius:6px;margin-top:6px;">
        <strong>Vision Commentary:</strong> {{ ch.llm_commentary }}
      </div>
      {% endif %}
      {% if ch.img_data_uri %}
      <img src="{{ ch.img_data_uri }}" alt="{{ ch.ticker }} candlestick chart">
      {% endif %}
    </div>
    {% endfor %}
  </div>

  <h2 id="deepdives">6. Top 5 Deep Dives</h2>
  {% for d in deep_dives %}
  <div class="deep-card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
      <div>
        <strong style="font-size:15.5px;">#{{ d.diversified_rank }} {{ d.ticker }} — {{ d.company_name }}</strong>
        <span class="badge b-gray">{{ d.sector }} · {{ d.fin_type }}</span>
        {% if d.is_capital_intensive %}<span class="badge b-blue">Cap-Intensive</span>{% endif %}
        {% if d.is_asset_light %}<span class="badge b-purple">Asset-Light</span>{% endif %}
        {% if d.is_cyclical %}<span class="badge b-amber">Cyclical</span>{% endif %}
        <span class="badge {% if d.quality_grade in ('A+','A') %}b-green{% elif d.quality_grade == 'B' %}b-blue{% else %}b-amber{% endif %}">Quality {{ d.quality_grade }} ({{ d.quality_score_9 }}/9)</span>
        <span class="badge b-gray">{{ d.horizon_fit }}</span>
      </div>
      <div>
        <strong>CMP ₹{{ fmt_num(d.cmp, 2) }}</strong> &nbsp;
        <span class="badge {% if d.valuation_status == 'Undervalued' %}b-green{% elif d.valuation_status == 'Overvalued' %}b-red{% else %}b-blue{% endif %}">{{ d.valuation_status }}</span>
      </div>
    </div>
    <div class="meta-row">
      <span>Factor Z: <strong>{{ fmt_num(d.factor_zscore, 2) }}</strong> · E[α]: <strong>{{ fmt_num(d.expected_alpha_pct, 2, suffix='%') }}</strong></span>
      <span>Composite: <strong>{{ fmt_num(d.composite_score, 2) }}</strong> (raw F {{ fmt_num(d.raw_fundamental_score, 1) }} / V {{ fmt_num(d.raw_valuation_score, 1) }} / T {{ fmt_num(d.raw_technical_score, 1) }} · shrink {{ "%.2fx"|format(d.shrink_factor) }})</span>
      <span>P/E: <strong>{{ fmt_num(d.f.pe_ratio, 1, suffix='x') }}</strong></span>
      <span>P/B: <strong>{{ fmt_num(d.f.pb_ratio, 2, suffix='x') }}</strong></span>
      <span>ROE: <strong>{{ fmt_num(d.f.roe, 1, suffix='%') }}</strong></span>
      {% if d.is_lender_bfsi %}
      <span>GNPA: <strong>{{ fmt_num(d.f.gnpa_pct, 2, suffix='%') }}</strong></span>
      <span>NNPA: <strong>{{ fmt_num(d.f.nnpa_pct, 2, suffix='%') }}</strong></span>
      <span>NIM: <strong>{{ fmt_num(d.f.nim_pct, 2, suffix='%') }}</strong></span>
      <span>CASA: <strong>{{ fmt_num(d.f.casa_pct, 1, suffix='%') }}</strong></span>
      <span>CAR: <strong>{{ fmt_num(d.f.car_pct, 1, suffix='%') }}</strong></span>
      {% if d.f.nim_pct is none and d.f.casa_pct is none and d.f.car_pct is none %}<span style="color:#92400e;">(Note: Screener free HTML populates GNPA/NNPA only; NIM/CASA/CAR unpopulated)</span>{% endif %}
      {% else %}
      <span>ROCE: <strong>{{ fmt_num(d.f.roce, 1, suffix='%') }}</strong></span>
      <span>D/E: <strong>{{ fmt_num(d.f.debt_to_equity, 2, suffix='x') }}</strong></span>
      <span>Net Debt/EBITDA: <strong>{{ fmt_num(d.f.net_debt_to_ebitda, 2, suffix='x') }}</strong></span>
      {% endif %}
      <span>Latest Qtr: <strong>{{ d.f.latest_quarter_label or '—' }}</strong></span>
    </div>
    <div style="font-size:12px;color:#334155;"><strong>Valuation Notes:</strong> {{ d.valuation_justification }}</div>
    <div class="pro-strip">
      <span><strong>Pro-Desk Intraday:</strong></span>
      <span>ADX(14): <strong>{{ fmt_num(d.t.adx_14, 1) }}</strong> (+DI {{ fmt_num(d.t.plus_di_14, 1) }} / -DI {{ fmt_num(d.t.minus_di_14, 1) }})</span>
      <span>Supertrend: <strong style="color:{% if d.t.supertrend_dir == 'BULLISH' %}#065f46{% elif d.t.supertrend_dir == 'BEARISH' %}#991b1b{% else %}#334155{% endif %};">{{ d.t.supertrend_dir or '—' }}</strong> ({{ fmt_num(d.t.supertrend_level, 2) }})</span>
      <span>VWAP(20): <strong>{{ fmt_num(d.t.vwap_20, 2) }}</strong> (Z {{ fmt_num(d.t.vwap_zscore, 2) }})</span>
      <span>TTM Squeeze: <strong>{{ (d.t.ttm_squeeze_status or 'NO_SQUEEZE').replace('_', ' ') }}</strong></span>
      <span>StochRSI: <strong>{{ fmt_num(d.t.stoch_rsi_14, 1) }}</strong></span>
      <span>CPR: <strong>{{ fmt_num(d.t.cpr_pivot, 2) }}</strong> (W {{ fmt_num(d.t.cpr_width_pct, 2, suffix='%') }}{% if d.t.is_narrow_cpr %} · <strong>NARROW CPR</strong>{% endif %})</span>
      <span>Camarilla R3/R4: <strong>{{ fmt_num(d.t.cam_r3, 2) }} / {{ fmt_num(d.t.cam_r4, 2) }}</strong> · S3/S4: <strong>{{ fmt_num(d.t.cam_s3, 2) }} / {{ fmt_num(d.t.cam_s4, 2) }}</strong></span>
    </div>
    {% if d.news %}
    <ul class="news-list">
      {% for n in d.news %}
      <li>
        <span class="badge {% if n.sentiment_tag == 'POSITIVE' %}b-green{% elif n.sentiment_tag == 'NEGATIVE' %}b-red{% else %}b-gray{% endif %}">{{ n.sentiment_tag }}</span>
        {% if n.safe_url %}<a href="{{ n.safe_url }}" target="_blank" rel="noopener noreferrer">{{ n.headline }}</a>{% else %}{{ n.headline }}{% endif %}
        <span style="color:#64748b;">({{ n.source }}, {{ n.date }})</span>
      </li>
      {% endfor %}
    </ul>
    {% endif %}
  </div>
  {% endfor %}

  {% if portfolio and portfolio.positions %}
  <h2 id="portfolio">7. Portfolio &amp; Risk</h2>
  <div class="card">
    <div class="meta-row">
      <span>Ref Capital: <strong>₹{{ fmt_num(portfolio.capital_inr, 0) }}</strong></span>
      <span>Invested: <strong>{{ portfolio.invested_weight_pct }}%</strong> · Cash: <strong>{{ portfolio.cash_weight_pct }}%</strong></span>
      {% if portfolio.risk %}
      <span>Ann. Vol: <strong>{{ portfolio.risk.ann_volatility_pct }}%</strong></span>
      <span>Hist. MDD: <strong>{{ portfolio.risk.historical_mdd_pct }}%</strong></span>
      <span>1D VaR (95%): <strong>{{ portfolio.risk.var_95_1d_pct }}%</strong> (₹{{ fmt_num(portfolio.risk.var_95_1d_inr, 0) }})</span>
      <span>1D CVaR (95%): <strong>{{ portfolio.risk.cvar_95_1d_pct }}%</strong></span>
      <span>10D VaR (95%): <strong>{{ portfolio.risk.var_95_10d_pct }}%</strong></span>
      <span>Param. 1D VaR (95%): <strong>{{ portfolio.risk.parametric_var_95_1d_pct }}%</strong></span>
      <span>LW Shrinkage δ: <strong>{{ portfolio.risk.lw_shrinkage_intensity }}</strong></span>
      {% if portfolio.risk.tracking_error_pct is not none %}<span>Tracking Error: <strong>{{ portfolio.risk.tracking_error_pct }}%</strong></span>{% endif %}
      <span>Beta: <strong>{{ portfolio.risk.beta_vs_benchmark }}</strong></span>
      <span>Sector HHI: <strong>{{ portfolio.risk.sector_hhi }}</strong></span>
      {% endif %}
    </div>
    {% if portfolio.risk %}
    <div style="font-size:12px;color:#334155;margin-bottom:8px;">
      <strong>Stress Tests (Beta-Scaled):</strong>
      Market -5% → <strong>{{ portfolio.risk.stress_nifty_m5_pct }}%</strong> ·
      -10% → <strong>{{ portfolio.risk.stress_nifty_m10_pct }}%</strong> ·
      -20% → <strong>{{ portfolio.risk.stress_nifty_m20_pct }}%</strong>
      {% if portfolio.risk.worst_realized_20d_pct is not none %}
       &nbsp;|&nbsp; Worst Realized 5D / 20D: <strong>{{ portfolio.risk.worst_realized_5d_pct }}%</strong> / <strong>{{ portfolio.risk.worst_realized_20d_pct }}%</strong>
      {% endif %}
    </div>
    {% endif %}
    <table>
      <thead><tr><th>Ticker</th><th>Sector</th><th class="num">CMP (₹)</th><th class="num">Weight %</th><th class="num">Alloc (₹)</th><th class="num">Shares</th><th class="num">Ann Vol</th><th class="num">MCTR</th><th class="num">Risk %</th><th class="num">Chandelier Trail SL</th></tr></thead>
      <tbody>
      {% for p in portfolio.positions %}
        <tr>
          <td><strong>{{ p.ticker }}</strong></td>
          <td>{{ p.sector }}</td>
          <td class="num">{{ fmt_num(p.cmp, 2) }}</td>
          <td class="num"><strong>{{ fmt_num(p.weight_pct, 2, suffix='%') }}</strong></td>
          <td class="num">{{ fmt_num(p.alloc_inr, 0) }}</td>
          <td class="num">{{ p.shares }}</td>
          <td class="num">{{ fmt_num(p.ann_vol_pct, 1, suffix='%') }}</td>
          <td class="num">{{ fmt_num(p.mctr_pct, 1, suffix='%') }}</td>
          <td class="num">{{ fmt_num(p.risk_contrib_pct, 1, suffix='%') }}</td>
          <td class="num">{{ fmt_num(p.trailing_stop_chandelier, 2) }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
    {% if portfolio.high_corr_pairs %}
    <div style="font-size:11.5px;color:#92400e;margin-top:6px;">
      <strong>High-Correlation Pairs (|r| &ge; 0.75):</strong>
      {% for cp in portfolio.high_corr_pairs %}{{ cp.ticker_a }}–{{ cp.ticker_b }} ({{ cp.corr }}){% if not loop.last %}, {% endif %}{% endfor %}
    </div>
    {% endif %}
  </div>
  {% endif %}

  <h2 id="exceptions">8. Exceptions</h2>
  <div class="card">
    <div class="card-tools"><input type="search" class="filter" placeholder="Filter tickers…" aria-label="Filter table rows" oninput="filterRows(this)"></div>
    {% if exceptions %}
    <table>
      <thead><tr><th>Ticker</th><th>Category</th><th>Gate A Status</th><th>Freshness</th><th class="num">Conf.</th><th>Detail / Reason</th></tr></thead>
      <tbody>
      {% for ex in exceptions %}
        <tr>
          <td><strong>{{ ex.ticker }}</strong></td>
          <td><span class="badge {% if ex.category in ('QUARANTINED','DISQUALIFIED') %}b-red{% else %}b-amber{% endif %}">{{ ex.category }}</span></td>
          <td>{{ ex.gate_a_status }}</td>
          <td>{{ ex.freshness_status }}</td>
          <td class="num">{{ fmt_num(ex.confidence_score, 1) }}</td>
          <td style="font-size:11.5px;">{{ ex.reason }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
    {% else %}
    <div class="empty-state">Zero quarantined, disqualified, or flagged tickers in this run.</div>
    {% endif %}
  </div>

  
  <h2 id="audit">Appendix — Gate B Consistency Check</h2>
  <details class="collapse">
    <summary>Gate B: {{ audit_summary.overall_status.replace('_', ' ') }} · {{ audit_summary.passed_count }} pass · {{ audit_summary.warn_count }} warn · {{ audit_summary.not_checked_count }} not checked · {{ audit_summary.fail_count }} fail</summary>
    <div class="banner {{ audit_summary.overall_status }}">
        <strong>Gate B Internal Consistency Check — {{ audit_summary.overall_status.replace('_', ' ') }}</strong>
        <span style="font-size:12px;color:#334155;">
          &nbsp;|&nbsp; Warn/Quarantine Ratio: {{ audit_summary.warn_ratio_pct }}%
          &nbsp;|&nbsp; Active Unknown-Pledge Stocks: {{ audit_summary.unknown_pledge_count }}
          &nbsp;|&nbsp; {{ session.resolution_note }}
        </span>
        <div style="font-size:11.5px;color:#334155;margin-top:6px;">
          <strong>Data Feed Coverage:</strong>
          F&amp;O list: <code>{{ data_coverage.fno_list_source or "unknown" }}</code> ·
          F&amp;O ban: <strong>{{ "LOADED" if data_coverage.fno_ban_loaded else "NOT CHECKED" }}</strong> ·
          Surveillance (ASM/GSM): <strong>{{ "LOADED" if data_coverage.surveillance_loaded else "NOT CHECKED" }}</strong> ·
          Earnings/Ex-Dates: <strong>{{ "LOADED" if data_coverage.events_loaded else "NOT CHECKED" }}</strong>
          {% if adj_seam_refreshed %} · Split/Bonus Re-pulls: <strong>{{ adj_seam_refreshed | join(", ") }}</strong>{% endif %}
        </div>
        <table style="margin-top:10px;">
          <thead><tr><th>#</th><th>Audit Check</th><th>Status</th><th>Detail</th></tr></thead>
          <tbody>
          {% for ck in audit_summary.checks %}
            <tr>
              <td>{{ ck.check_id }}</td>
              <td><strong>{{ ck.name }}</strong></td>
              <td>
                <span class="badge {% if ck.status == 'PASS' %}b-green{% elif ck.status == 'NOTE' %}b-blue{% elif ck.status in ('WARN','NOT_CHECKED') %}b-amber{% else %}b-red{% endif %}">
                  {{ ck.status }}
                </span>
              </td>
              <td>{{ ck.detail }}</td>
            </tr>
          {% endfor %}
          </tbody>
        </table>
      </div>
  </details>

  </div><!-- /#market-india -->

  {% if us_market and us_market.enabled %}
  <div id="market-us" class="market-panel">
    <div class="regime-bar">
      <div>
        <strong>US Session Status (India Investor View):</strong>
        <span class="badge {% if us_market.timeline.status == 'REGULAR_OPEN' %}b-green{% elif us_market.timeline.status in ('PRE_MARKET','AFTER_HOURS') %}b-amber{% else %}b-gray{% endif %}">
          {{ us_market.timeline.status_label }}
        </span>
        &nbsp;<span style="color:#475569;font-size:12px;">{{ us_market.timeline.tz_regime }} · Source: {{ us_market.source_note }}</span>
      </div>
      <div style="font-size:12px;color:#334155;">
        India: <strong>{{ us_market.timeline.now_ist }}</strong> ·
        New York: <strong>{{ us_market.timeline.now_ny }}</strong> ·
        USD/INR: <strong>₹{{ fmt_num(us_market.usdinr, 2) }}</strong>
      </div>
    </div>

    <h2 id="us-timeline">Trading Timeline (IST)</h2>
    <div class="card">
      <table>
        <thead><tr><th>US Trading Session</th><th>New York Time</th><th>India Standard Time (IST)</th><th>Execution Guidance for Indian Traders</th></tr></thead>
        <tbody>
        {% for s in us_market.timeline.schedule %}
          <tr>
            <td><strong>{{ s.session }}</strong></td>
            <td>{{ s.ny_time }}</td>
            <td><strong>{{ s.ist_time }}</strong></td>
            <td style="font-size:12px;color:#334155;">{{ s.note }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      <ul class="news-list" style="margin-top:10px;">
        {% for note in us_market.timeline.india_investor_notes %}
        <li>{{ note }}</li>
        {% endfor %}
      </ul>
    </div>

    <h2 id="us-leaderboard">Leaderboard</h2>
    <div class="card">
      {% if us_market.stocks %}
      <table>
        <thead>
          <tr>
            <th>#</th><th>Ticker</th><th>Company</th><th>Sector</th>
            <th class="num">CMP ($)</th><th class="num">CMP (₹)</th>
            <th class="num">P/E</th><th class="num">ROE%</th>
            <th class="num">F</th><th class="num">V</th><th class="num">T</th>
            <th class="num">Z</th><th class="num">E[α]</th><th class="num">Comp</th>
            <th>Valuation</th><th>Bias</th><th class="num">SL / Tgt ($)</th>
          </tr>
        </thead>
        <tbody>
        {% for u in us_market.stocks %}
          <tr>
            <td><strong>{{ u.rank }}</strong></td>
            <td><strong>{{ u.ticker }}</strong></td>
            <td>{{ u.company_name }}</td>
            <td>{{ u.sector }}</td>
            <td class="num">${{ fmt_num(u.cmp_usd, 2) }}</td>
            <td class="num">₹{{ fmt_num(u.cmp_inr, 0) }}</td>
            <td class="num">{{ fmt_num(u.pe, 1) }}</td>
            <td class="num">{{ fmt_num(u.roe, 1) }}</td>
            <td class="num">{{ fmt_num(u.fundamental_score, 1) }}</td>
            <td class="num">{{ fmt_num(u.valuation_score, 1) }}</td>
            <td class="num">{{ fmt_num(u.technical_score, 1) }}</td>
            <td class="num">{{ fmt_num(u.factor_zscore, 2) }}</td>
            <td class="num">{{ fmt_num(u.expected_alpha_pct, 2, suffix='%') }}</td>
            <td class="num"><strong>{{ fmt_num(u.composite_score, 2) }}</strong><div class="scorebar"><span style="width:{{ u.composite_score }}%"></span></div></td>
            <td><span class="badge {% if u.valuation_status == 'Undervalued' %}b-green{% elif u.valuation_status == 'Overvalued' %}b-red{% else %}b-blue{% endif %}">{{ u.valuation_status }}</span></td>
            <td><span class="badge {% if u.bias == 'BUY' %}b-green{% elif u.bias == 'AVOID' %}b-red{% else %}b-gray{% endif %}">{{ u.bias }}</span></td>
            <td class="num">{% if u.stop_usd %}${{ fmt_num(u.stop_usd, 2) }} / ${{ fmt_num(u.target_usd, 2) }}{% else %}—{% endif %}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      {% else %}
      <div class="empty-state">No US equities data loaded in this run.</div>
      {% endif %}
    </div>

    <h2 id="us-setups">Intraday, Swing &amp; Long-Term Setups</h2>
    <div class="card">
      <h3>Top US Intraday Pro Setups (ADX, Supertrend, VWAP Z, TTM Squeeze, Camarilla R3/S3)</h3>
      {% if us_market.intraday_picks %}
      <table>
        <thead>
          <tr>
            <th>Ticker</th><th class="num">CMP ($)</th><th class="num">Intra Score</th>
            <th class="num">ADX(14)</th><th>Supertrend</th><th class="num">VWAP Z</th>
            <th>TTM Squeeze</th><th class="num">Camarilla S3 / R3 ($)</th><th>CPR</th>
          </tr>
        </thead>
        <tbody>
        {% for u in us_market.intraday_picks %}
          <tr>
            <td><strong>{{ u.ticker }}</strong></td>
            <td class="num">${{ fmt_num(u.cmp_usd, 2) }}</td>
            <td class="num"><strong>{{ fmt_num(u.intraday_score, 1) }}</strong></td>
            <td class="num">{{ fmt_num(u.adx_14, 1) }}</td>
            <td><span class="badge {% if u.supertrend_dir == 'BULLISH' %}b-green{% else %}b-red{% endif %}">{{ u.supertrend_dir }} ({{ fmt_num(u.supertrend_level, 2) }})</span></td>
            <td class="num">{{ fmt_num(u.vwap_zscore, 2) }}</td>
            <td>{{ (u.ttm_squeeze_status or 'NO_SQUEEZE').replace('_', ' ') }}</td>
            <td class="num">${{ fmt_num(u.cam_s3, 2) }} / ${{ fmt_num(u.cam_r3, 2) }}</td>
            <td>{% if u.is_narrow_cpr %}<span class="badge b-purple">NARROW CPR</span>{% else %}Normal{% endif %}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
      {% else %}
      <div class="empty-state">No US intraday setups available.</div>
      {% endif %}
    </div>

    <div class="two-col">
      <div class="card">
        <h3>US Short-Term Swing Leaders</h3>
        {% if us_market.swing_picks %}
        <table>
          <thead><tr><th>Ticker</th><th class="num">CMP ($)</th><th class="num">Swing</th><th class="num">RSI(14)</th><th class="num">OU Half-Life</th><th>Bias</th></tr></thead>
          <tbody>
          {% for u in us_market.swing_picks %}
            <tr>
              <td><strong>{{ u.ticker }}</strong></td>
              <td class="num">${{ fmt_num(u.cmp_usd, 2) }}</td>
              <td class="num"><strong>{{ fmt_num(u.swing_score, 1) }}</strong></td>
              <td class="num">{{ fmt_num(u.rsi_14, 1) }}</td>
              <td class="num">{{ fmt_num(u.ou_half_life_days, 1, suffix='d') }}</td>
              <td><span class="badge {% if u.bias == 'BUY' %}b-green{% elif u.bias == 'AVOID' %}b-red{% else %}b-gray{% endif %}">{{ u.bias }}</span></td>
            </tr>
          {% endfor %}
          </tbody>
        </table>
        {% else %}
        <div class="empty-state">No US swing setups available.</div>
        {% endif %}
      </div>

      <div class="card">
        <h3>US Long-Term Core Compounders</h3>
        {% if us_market.long_term_picks %}
        <table>
          <thead><tr><th>Ticker</th><th>Sector</th><th class="num">LT Score</th><th class="num">ROE%</th><th class="num">Rev Gr%</th><th>Valuation</th></tr></thead>
          <tbody>
          {% for u in us_market.long_term_picks %}
            <tr>
              <td><strong>{{ u.ticker }}</strong></td>
              <td>{{ u.sector }}</td>
              <td class="num"><strong>{{ fmt_num(u.lt_score, 1) }}</strong></td>
              <td class="num">{{ fmt_num(u.roe, 1, suffix='%') }}</td>
              <td class="num">{{ fmt_num(u.rev_growth_pct, 1, suffix='%') }}</td>
              <td><span class="badge {% if u.valuation_status == 'Undervalued' %}b-green{% elif u.valuation_status == 'Overvalued' %}b-red{% else %}b-blue{% endif %}">{{ u.valuation_status }}</span></td>
            </tr>
          {% endfor %}
          </tbody>
        </table>
        {% else %}
        <div class="empty-state">No US long-term qualifiers met threshold.</div>
        {% endif %}
      </div>
    </div>
  </div><!-- /#market-us -->
  {% endif %}

  <div class="disclaimer">
    <strong>Regulatory, ToS &amp; Data-Source Notice:</strong>
    This software and report are generated strictly for <strong>personal educational and quantitative research purposes</strong>.
    They do <strong>not</strong> constitute investment advice, stock recommendations, or research reports under the
    SEBI (Research Analysts) Regulations, 2014 (as amended). Any public distribution, advisory use, or monetization of
    buy/sell levels in India requires applicable SEBI registration. Third-party free websites (Screener.in, Yahoo Finance,
    NSE/BSE archives, optional adapters) are governed by their respective Terms of Service; for commercial or high-frequency
    live trading, license official exchange/vendor data feeds (e.g., NSE Data &amp; Analytics, broker APIs).
    Verify corporate actions, F&amp;O ban lists, ASM/GSM surveillance status, and live broker quotes before placing orders.
    Sources used in this run: {{ sources_used | join(', ') }}.
  </div>
</main>
</div>
<script>
function showMarketTab(id, btn) {
  document.querySelectorAll('.market-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.market-tab-btn').forEach(b => b.classList.remove('active'));
  const el = document.getElementById(id);
  if (el) el.classList.add('active');
  if (btn) btn.classList.add('active');
}
function showTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
const savedY = sessionStorage.getItem('scrollY');
if (savedY !== null) window.scrollTo(0, parseInt(savedY, 10) || 0);
window.addEventListener('beforeunload', () => sessionStorage.setItem('scrollY', String(window.scrollY)));
function goIndia() { showMarketTab('market-india', document.querySelector('.market-tab-btn')); }
function filterRows(input) {
  const q = input.value.trim().toLowerCase();
  const scope = input.closest('.card') || document;
  scope.querySelectorAll('table tbody tr').forEach(r => { r.style.display = r.textContent.toLowerCase().includes(q) ? '' : 'none'; });
}
const spy = new IntersectionObserver(entries => {
  entries.forEach(e => { if (e.isIntersecting) document.querySelectorAll('.topnav a[data-spy]').forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + e.target.id)); });
}, { rootMargin: '-35% 0px -55% 0px' });
document.querySelectorAll('h2[id], .grid-4[id]').forEach(s => spy.observe(s));
</script>
</body>
</html>
"""


class ReportGenerator:
    """Generates both `.md` and auto-escaped `.html` research reports."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.jinja_env = Environment(
            autoescape=select_autoescape(enabled_extensions=("html", "xml"), default_for_string=True, default=True)
        )
        self.jinja_env.globals["fmt_num"] = _fmt_num

    def generate(
        self,
        *,
        run_date: str,
        report_stem: str,
        is_demo: bool,
        etl_meta: dict[str, Any],
        session_info: MarketSessionInfo,
        regime: MarketRegime,
        analytics: dict[str, dict[str, Any]],
        audit_df: pd.DataFrame,
        chart_rows: list[dict[str, Any]],
        ranking_bundle: dict[str, Any],
        audit_summary: FinalAuditSummary,
        outcome_bundle: dict[str, Any],
        news_df: pd.DataFrame,
        session_timing: str = "POST_CLOSE",
        replay_lookahead_warning: bool = False,
        portfolio_bundle: dict[str, Any] | None = None,
        us_bundle: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        self.cfg.report_dir.mkdir(parents=True, exist_ok=True)
        audit_map = (
            {str(r["ticker"]): r for r in audit_df.to_dict(orient="records")}
            if (audit_df is not None and not audit_df.empty)
            else {}
        )
        news_by_tkr: dict[str, list[dict[str, Any]]] = {}
        if news_df is not None and not news_df.empty:
            for r in news_df.to_dict(orient="records"):
                tkr = str(r["ticker"])
                news_by_tkr.setdefault(tkr, []).append(
                    {
                        "headline": str(r.get("headline") or ""),
                        "source": str(r.get("source") or ""),
                        "date": str(r.get("date") or ""),
                        "sentiment_tag": str(r.get("sentiment_tag") or "NEUTRAL"),
                        "safe_url": sanitize_http_url(r.get("url")),
                    }
                )

        top_master_ctx: list[dict[str, Any]] = []
        for r in ranking_bundle.get("top_master", []):
            tkr = r["ticker"]
            it = analytics[tkr]
            aud = audit_map.get(tkr, {})
            top_master_ctx.append(
                {
                    **r,
                    "company_name": it["company_name"],
                    "sector": it["sector"],
                    "fin_type": it["fin_type"],
                    "is_lender_bfsi": it["is_lender_bfsi"],
                    "is_capital_intensive": it["is_capital_intensive"],
                    "is_asset_light": it["is_asset_light"],
                    "is_cyclical": it["is_cyclical"],
                    "surveillance_flag": it["surveillance_flag"],
                    "cmp": it["technicals"].get("cmp") or it["fundamentals"].get("cmp"),
                    "latest_price_date": aud.get("latest_price_date") or "—",
                    "quality_grade": it.get("quality_grade", "B"),
                    "quality_score_9": it.get("quality_score_9", 5),
                    "horizon_fit": it.get("horizon_fit", "Watchlist / Defensive"),
                    "f": it["fundamentals"],
                    "t": it["technicals"],
                    "news": news_by_tkr.get(tkr, [])[:3],
                }
            )

        chart_cards = []
        for ch in chart_rows or []:
            if ch.get("chart_image_path"):
                chart_cards.append({**ch, "img_data_uri": _encode_png_b64(ch.get("chart_image_path"))})

        # Exceptions table: quarantined + disqualified + active Gate A WARN
        exceptions: list[dict[str, Any]] = []
        dq_map = {r["ticker"]: r for r in ranking_bundle.get("disqualified", [])}
        for tkr, aud in sorted(audit_map.items()):
            st = str(aud.get("overall_status") or "")
            if st == "QUARANTINED":
                iss = json.loads(aud.get("issues_json") or "[]")
                exceptions.append(
                    {
                        "ticker": tkr,
                        "category": "QUARANTINED",
                        "gate_a_status": st,
                        "freshness_status": aud.get("freshness_status"),
                        "confidence_score": aud.get("confidence_score"),
                        "reason": "; ".join(iss) or "Critical Gate A failure",
                    }
                )
            elif tkr in dq_map:
                exceptions.append(
                    {
                        "ticker": tkr,
                        "category": "DISQUALIFIED",
                        "gate_a_status": st,
                        "freshness_status": aud.get("freshness_status"),
                        "confidence_score": aud.get("confidence_score"),
                        "reason": dq_map[tkr].get("disqualify_reason") or "Hard filter breach",
                    }
                )
            elif st == "WARN":
                warns = json.loads(aud.get("warnings_json") or "[]")
                exceptions.append(
                    {
                        "ticker": tkr,
                        "category": "WARN",
                        "gate_a_status": st,
                        "freshness_status": aud.get("freshness_status"),
                        "confidence_score": aud.get("confidence_score"),
                        "reason": "; ".join(warns) or "Gate A warning",
                    }
                )

        # Also log any ticker blocked from Intraday by surveillance
        for tkr, it in sorted(analytics.items()):
            if it.get("surveillance_flag") not in (None, "", "NONE") and tkr not in dq_map:
                exceptions.append(
                    {
                        "ticker": tkr,
                        "category": f"SURVEILLANCE ({it['surveillance_flag']})",
                        "gate_a_status": audit_map.get(tkr, {}).get("overall_status", "—"),
                        "freshness_status": audit_map.get(tkr, {}).get("freshness_status", "—"),
                        "confidence_score": audit_map.get(tkr, {}).get("confidence_score"),
                        "reason": f"Blocked from Intraday MIS & Swing BUY due to {it['surveillance_flag']} surveillance.",
                    }
                )

        out_summary = outcome_bundle.get("summary") or {"total": 0}
        out_rows = outcome_bundle.get("rows") or []

        ctx = {
            "run_date": run_date,
            "is_demo": is_demo,
            "mode_label": "OFFLINE DEMO (Fictional SAMPLE_*)" if is_demo else "LIVE",
            "session": session_info,
            "regime": regime,
            "requested_count": len(etl_meta.get("requested_tickers") or []),
            "failed_count": len(etl_meta.get("failed_tickers") or []),
            "failed_tickers": list(etl_meta.get("failed_tickers") or []),
            "data_coverage": dict(etl_meta.get("data_coverage") or {}),
            "adj_seam_refreshed": list(etl_meta.get("adj_seam_refreshed") or []),
            "session_timing": session_timing,
            "replay_lookahead_warning": replay_lookahead_warning,
            "portfolio": portfolio_bundle or {},
            "us_market": us_bundle or {},
            "active_count": sum(1 for r in ranking_bundle.get("ranking_rows", []) if not r["is_disqualified"]),
            "disqualified_count": len(ranking_bundle.get("disqualified", [])),
            "quarantined_count": sum(1 for a in audit_map.values() if a.get("overall_status") == "QUARANTINED"),
            "audit_summary": audit_summary,
            "chart_mode": self.cfg.analysis.chart_score_mode,
            "chart_cards": chart_cards,
            "outcome_summary": out_summary,
            "outcome_rows": out_rows,
            "top_master": top_master_ctx,
            "deep_dives": top_master_ctx[:5],
            "max_per_sector": self.cfg.scoring.max_per_sector_top_n,
            "intraday_buy": ranking_bundle.get("intraday_buy", []),
            "intraday_sell": ranking_bundle.get("intraday_sell", []),
            "swing_buy": ranking_bundle.get("swing_buy", []),
            "swing_sell": ranking_bundle.get("swing_sell", []),
            "intraday_all": ranking_bundle.get("intraday", []),
            "swing_all": ranking_bundle.get("swing", []),
            "lt_all": ranking_bundle.get("long_term", []),
            "cost_intra": f"{self.cfg.scoring.roundtrip_cost_intraday_pct:.2f}",
            "cost_swing": f"{self.cfg.scoring.roundtrip_cost_swing_pct:.2f}",
            "exceptions": exceptions,
            "sources_used": etl_meta.get("sources_used") or [],
        }

        html_path = self.cfg.report_dir / f"{report_stem}.html"
        md_path = self.cfg.report_dir / f"{report_stem}.md"

        tmpl = self.jinja_env.from_string(_HTML_TEMPLATE)
        html_path.write_text(tmpl.render(**ctx), encoding="utf-8")
        md_path.write_text(self._render_markdown(ctx), encoding="utf-8")

        logger.info("Phase 5 generated HTML (%s) and Markdown (%s).", html_path.name, md_path.name)
        return {"html": html_path, "markdown": md_path}

    def _render_markdown(self, ctx: dict[str, Any]) -> str:
        lines: list[str] = [
            f"# Indian Equity Quantitative Research Report (Marc 5 v3.1 — Research Only) — {ctx['run_date']}",
            "",
            f"- **Mode:** {ctx['mode_label']}",
            f"- **Anchor NSE Session:** {ctx['session'].expected_ohlcv_date.isoformat()} ({ctx['session'].session_label})",
            f"- **Market Regime:** {ctx['regime'].label} | NIFTY 50 {_fmt_num(ctx['regime'].nifty_close, 1)} | VIX {_fmt_num(ctx['regime'].vix, 2)} | Size Multiplier {ctx['regime'].size_multiplier:.2f}x",
            f"- **Gate B Final Audit (8 Checks):** **{ctx['audit_summary'].overall_status}** ({ctx['audit_summary'].passed_count} PASS, {ctx['audit_summary'].note_count} NOTE, {ctx['audit_summary'].not_checked_count} NOT_CHECKED, {ctx['audit_summary'].warn_count} WARN, {ctx['audit_summary'].fail_count} FAIL)",
            f"- **Coverage:** {ctx['active_count']} active / {ctx['requested_count']} requested ({ctx['disqualified_count']} disqualified, {ctx['quarantined_count']} quarantined, {ctx['failed_count']} failed)",
            "",
        ]
        if ctx["is_demo"]:
            lines.append("> **DEMO NOTICE:** All `SAMPLE_*` symbols and prices are strictly fictional offline test fixtures.")
            lines.append("")
        if ctx.get("session_timing") == "PRE_MARKET" and not ctx["is_demo"]:
            lines.append(
                f"> **PRE-MARKET SNAPSHOT — STALE AFTER 09:15 IST OPEN:** "
                f"Intraday setups and prior-session `gap_pct` reflect {ctx['session'].expected_ohlcv_date.isoformat()}. "
                "Verify live opening quotes and F&O ban status after 09:15 IST."
            )
            lines.append("")
        if ctx.get("replay_lookahead_warning"):
            lines.append(
                f"> **HISTORICAL REPLAY LOOK-AHEAD WARNING:** `--allow-replay-lookahead` used for {ctx['run_date']}; "
                "fundamentals reflect snapshots outside that date."
            )
            lines.append("")
        if ctx.get("failed_tickers"):
            lines.append(
                f"> **MISSING / FAILED TICKERS ({len(ctx['failed_tickers'])}):** {', '.join(ctx['failed_tickers'])}"
            )
            lines.append("")

        lines.append("## Gate B Internal Consistency Check (8 Checks)")
        lines.append("| # | Check | Status | Detail |")
        lines.append("|---:|---|---|---|")
        for ck in ctx["audit_summary"].checks:
            lines.append(f"| {ck.check_id} | {ck.name} | {ck.status} | {ck.detail} |")
        lines.append("")

        os_d = ctx["outcome_summary"]
        lines.append("## Forward-Return Signal Scoreboard (`signal_outcomes`)")
        if os_d.get("total", 0) > 0:
            lines.append(
                f"Evaluated **{os_d['total']}** prior signals ({os_d['closed']} closed): "
                f"Hit Rate **{os_d.get('hit_rate_pct')}%**, Profit Factor **{_fmt_num(os_d.get('profit_factor'), 2)}**, "
                f"Avg 5D Ret **{_fmt_num(os_d.get('avg_ret_5d_pct'), 2, suffix='%')}**, "
                f"Avg 20D Alpha **{_fmt_num(os_d.get('avg_alpha_20d_pct'), 2, suffix='%')}**."
            )
        else:
            lines.append("No historical prior-date signals recorded yet.")
        lines.append("")

        lines.append(f"## Diversified Top {len(ctx['top_master'])} Master Leaderboard")
        lines.append("| Div# | Raw# | Ticker | Sector | CMP (₹) | Date | F | V | T | Z-Score | E[α] | Comp | Valuation | Bias |")
        lines.append("|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|")
        for m in ctx["top_master"]:
            lines.append(
                f"| {m['diversified_rank']} | {m['final_rank']} | {m['ticker']} | {m['sector']} | "
                f"{_fmt_num(m['cmp'], 2)} | {m['latest_price_date']} | "
                f"{_fmt_num(m['fundamental_score'], 1)} | {_fmt_num(m['valuation_score'], 1)} | "
                f"{_fmt_num(m['technical_score'], 1)} | {_fmt_num(m.get('factor_zscore'), 2)} | "
                f"{_fmt_num(m.get('expected_alpha_pct'), 2, suffix='%')} | "
                f"{_fmt_num(m['composite_score'], 2)} | {m['valuation_status']} | {m['trade_bias']} |"
            )
        lines.append("")

        for title, items in (
            ("Intraday BUY Bias", ctx["intraday_buy"]),
            ("Intraday SELL Bias", ctx["intraday_sell"]),
            ("Swing BUY Bias", ctx["swing_buy"]),
            ("Swing SELL / Exit Bias", ctx["swing_sell"]),
        ):
            lines.append(f"### {title} ({len(items)})")
            if not items:
                lines.append("_NO QUALIFYING TRADE SETUP TODAY (zero forced quota backfill)._")
            else:
                lines.append("| Ticker | Score | Entry | SL | Target | Net R:R | Qty/₹1L | F&O / Mode |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
                for x in items:
                    lines.append(
                        f"| {x['ticker']} | {_fmt_num(x['score'], 1)} | {_fmt_num(x['entry_ref'], 2)} | "
                        f"{_fmt_num(x['stop_loss_ref'], 2)} | {_fmt_num(x['target_ref'], 2)} | "
                        f"{_fmt_num(x['net_risk_reward'], 2, suffix='x')} | {x['qty_per_1l']} | {x.get('fno_note') or '—'} |"
                    )
            lines.append("")

        port = ctx.get("portfolio") or {}
        if port.get("positions"):
            prisk = port.get("risk") or {}
            lines.append(
                f"## Portfolio Construction & Risk (₹{_fmt_num(port.get('capital_inr'), 0)} · "
                f"Caps {port.get('max_stock_cap_pct')}% stock / {port.get('max_sector_cap_pct')}% sector)"
            )
            if prisk:
                lines.append(
                    f"- **Invested:** {port.get('invested_weight_pct')}% | **Cash:** {port.get('cash_weight_pct')}% | "
                    f"**Ann. Vol:** {prisk.get('ann_volatility_pct')}% | **Hist. MDD:** {prisk.get('historical_mdd_pct')}% | "
                    f"**1D VaR(95%):** {prisk.get('var_95_1d_pct')}% | **1D CVaR(95%):** {prisk.get('cvar_95_1d_pct')}% | "
                    f"**LW δ:** {prisk.get('lw_shrinkage_intensity')} | **TE:** {prisk.get('tracking_error_pct')}% | "
                    f"**Beta:** {prisk.get('beta_vs_benchmark')} | **Sector HHI:** {prisk.get('sector_hhi')}"
                )
                lines.append(
                    f"- **Stress Tests:** -5% mkt → {prisk.get('stress_nifty_m5_pct')}% | "
                    f"-10% mkt → {prisk.get('stress_nifty_m10_pct')}% | -20% mkt → {prisk.get('stress_nifty_m20_pct')}%"
                )
            lines.append("| Ticker | Sector | Weight % | Alloc (₹) | Shares | Chandelier SL |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for p in port["positions"]:
                lines.append(
                    f"| {p['ticker']} | {p['sector']} | {_fmt_num(p['weight_pct'], 2, suffix='%')} | "
                    f"{_fmt_num(p['alloc_inr'], 0)} | {p['shares']} | {_fmt_num(p['trailing_stop_chandelier'], 2)} |"
                )
            lines.append("")

        if ctx["exceptions"]:
            lines.append("## Audit Exceptions")
            lines.append("| Ticker | Category | Freshness | Conf | Reason |")
            lines.append("|---|---|---|---:|---|")
            for ex in ctx["exceptions"]:
                lines.append(
                    f"| {ex['ticker']} | {ex['category']} | {ex['freshness_status']} | "
                    f"{_fmt_num(ex['confidence_score'], 1)} | {ex['reason']} |"
                )
            lines.append("")

        usm = ctx.get("us_market") or {}
        if usm.get("enabled") and usm.get("stocks"):
            tl = usm.get("timeline") or {}
            lines.append("## US Equities (NYSE / NASDAQ — India Investor IST Timeline)")
            lines.append(
                f"- **US Status:** {tl.get('status_label', '—')} ({tl.get('tz_regime', '')}) | "
                f"**USD/INR:** ₹{_fmt_num(usm.get('usdinr'), 2)} | **Source:** {usm.get('source_note', '')}"
            )
            for s in tl.get("schedule") or []:
                lines.append(f"  - **{s['session']}:** {s['ny_time']} NY = **{s['ist_time']}**")
            lines.append("| # | Ticker | Sector | CMP ($) | CMP (₹) | Z | E[α] | Comp | Bias | ADX | Supertrend |")
            lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|")
            for u in usm["stocks"][:10]:
                lines.append(
                    f"| {u['rank']} | {u['ticker']} | {u['sector']} | ${_fmt_num(u['cmp_usd'], 2)} | "
                    f"₹{_fmt_num(u.get('cmp_inr'), 0)} | {_fmt_num(u.get('factor_zscore'), 2)} | "
                    f"{_fmt_num(u.get('expected_alpha_pct'), 2, suffix='%')} | {_fmt_num(u.get('composite_score'), 2)} | "
                    f"{u.get('bias', 'HOLD')} | {_fmt_num(u.get('adx_14'), 1)} | {u.get('supertrend_dir', '—')} |"
                )
            lines.append("")

        lines.append("## Regulatory & ToS Notice")
        lines.append(
            "Personal educational and quantitative research only — not SEBI-registered investment advice "
            "or a research report under SEBI (Research Analysts) Regulations, 2014. Verify live broker quotes, "
            "F&O ban lists, corporate actions, and third-party site Terms of Service before any use."
        )
        return "\n".join(lines) + "\n"
