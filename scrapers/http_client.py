"""Polite HTTP client with curl_cffi TLS impersonation, per-host 403 circuit breaker, caching & robots.txt guard."""

from __future__ import annotations

import hashlib
import logging
import random
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from config import ScrapingConfig, USER_AGENTS

logger = logging.getLogger(__name__)

try:
    from curl_cffi import requests as curl_requests  # type: ignore

    HAS_CURL_CFFI = True
except ImportError:
    curl_requests = None
    HAS_CURL_CFFI = False


class RobotsGuard:
    """Caches and evaluates live robots.txt directives per host."""

    def __init__(self, timeout_seconds: int = 10) -> None:
        self._timeout = timeout_seconds
        self._parsers: dict[str, RobotFileParser | None] = {}

    def is_allowed(self, url: str, user_agent: str = "*") -> bool:
        """Return True if robots.txt allows fetching `url` (or if robots.txt is unavailable)."""
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._parsers:
            robots_url = f"{origin}/robots.txt"
            parser = RobotFileParser()
            parser.set_url(robots_url)
            try:
                resp = requests.get(
                    robots_url,
                    headers={"User-Agent": USER_AGENTS[0]},
                    timeout=self._timeout,
                )
                if resp.status_code == 200 and resp.text:
                    parser.parse(resp.text.splitlines())
                    self._parsers[origin] = parser
                else:
                    self._parsers[origin] = None
            except requests.RequestException as exc:
                logger.debug("robots.txt fetch skipped for %s: %s", origin, exc)
                self._parsers[origin] = None

        cached = self._parsers[origin]
        if cached is None:
            return True
        try:
            return cached.can_fetch(user_agent, url)
        except Exception:
            return True


class PoliteHttpClient:
    """Rate-limited, retrying, disk-cached HTTP wrapper with per-host 403 circuit breaker.

    Automatically uses `curl_cffi.requests.Session(impersonate="chrome")` when installed
    to avoid TLS-fingerprint 403 blocks on NSE/BSE Akamai WAFs, falling back seamlessly
    to standard `requests.Session()`.
    """

    def __init__(
        self,
        cfg: ScrapingConfig,
        cache_dir: Path,
        *,
        host_403_circuit_threshold: int = 2,
    ) -> None:
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.host_403_circuit_threshold = max(1, host_403_circuit_threshold)

        if HAS_CURL_CFFI:
            self.session: Any = curl_requests.Session(impersonate="chrome")
            self.transport = "curl_cffi_chrome"
        else:
            self.session = requests.Session()
            self.transport = "requests"

        self.user_agent = random.choice(USER_AGENTS)
        self.session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept": (
                    "text/html,application/xhtml+xml,application/xml;q=0.9,"
                    "application/json;q=0.8,*/*;q=0.7"
                ),
                "Accept-Language": "en-IN,en-GB;q=0.9,en-US;q=0.8,en;q=0.7",
                "Connection": "keep-alive",
            }
        )
        self._last_request_by_host: dict[str, float] = {}
        self._host_403_streak: dict[str, int] = {}
        self._blocked_hosts: set[str] = set()
        self._robots = RobotsGuard(timeout_seconds=8)

    def is_host_blocked(self, url: str) -> bool:
        return urlparse(url).netloc in self._blocked_hosts

    def _cache_path(self, url: str, params: dict[str, Any] | None = None) -> Path:
        key = url if not params else f"{url}?{sorted(params.items())}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.cache"

    def _read_cache(self, path: Path, ttl_hours: float | None = None) -> bytes | None:
        if not self.cfg.enable_disk_cache or not path.exists():
            return None
        ttl = self.cfg.cache_ttl_hours if ttl_hours is None else ttl_hours
        age_hours = (time.time() - path.stat().st_mtime) / 3600.0
        if age_hours <= ttl:
            return path.read_bytes()
        return None

    def _write_cache(self, path: Path, content: bytes) -> None:
        if not self.cfg.enable_disk_cache:
            return
        try:
            path.write_bytes(content)
        except OSError as exc:
            logger.debug("Cache write failed for %s: %s", path.name, exc)

    def _wait_for_host(self, url: str, delay_range: tuple[float, float]) -> None:
        host = urlparse(url).netloc
        last = self._last_request_by_host.get(host)
        target_delay = random.uniform(delay_range[0], delay_range[1])
        if last is not None:
            elapsed = time.time() - last
            if elapsed < target_delay:
                time.sleep(target_delay - elapsed)
        self._last_request_by_host[host] = time.time()

    def get_bytes(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        delay_range: tuple[float, float] = (1.5, 3.0),
        ttl_hours: float | None = None,
        use_cache: bool = True,
        check_robots: bool = True,
        allow_404: bool = False,
    ) -> bytes | None:
        """Perform a polite HTTP GET with cache, robots check, fast-fail 403 circuit breaker, and backoff."""
        cache_file = self._cache_path(url, params)
        if use_cache:
            cached = self._read_cache(cache_file, ttl_hours=ttl_hours)
            if cached is not None:
                logger.debug("Cache hit: %s", url)
                return cached

        host = urlparse(url).netloc
        if host in self._blocked_hosts:
            logger.debug("Circuit open for blocked host %s — skipping %s", host, url)
            return None

        if check_robots and self.cfg.respect_robots_txt:
            if not self._robots.is_allowed(url, "*"):
                logger.warning("Blocked by robots.txt policy (skipping): %s", url)
                return None

        req_headers = dict(self.session.headers)
        if headers:
            req_headers.update(headers)

        for attempt in range(1, self.cfg.max_retries + 1):
            self._wait_for_host(url, delay_range)
            try:
                resp = self.session.get(
                    url,
                    params=params,
                    headers=req_headers,
                    timeout=self.cfg.timeout_seconds,
                )
                if resp.status_code == 200:
                    self._host_403_streak[host] = 0
                    if use_cache:
                        self._write_cache(cache_file, resp.content)
                    return resp.content
                if resp.status_code == 404 and allow_404:
                    self._host_403_streak[host] = 0
                    return None
                if resp.status_code == 403:
                    # Fast-fail on 403 (IP/WAF block) instead of burning 3x exponential backoff!
                    streak = self._host_403_streak.get(host, 0) + 1
                    self._host_403_streak[host] = streak
                    if streak >= self.host_403_circuit_threshold:
                        self._blocked_hosts.add(host)
                        logger.warning(
                            "HTTP 403 from %s (%d consecutive blocks) — opening circuit breaker for host '%s' for this run.",
                            url,
                            streak,
                            host,
                        )
                    else:
                        logger.warning("HTTP 403 from %s — fast-failing (streak %d/%d).", url, streak, self.host_403_circuit_threshold)
                    return None
                if resp.status_code in (429, 500, 502, 503, 504):
                    sleep_s = (self.cfg.backoff_base_seconds ** attempt) + random.uniform(0.5, 1.5)
                    logger.warning(
                        "HTTP %s from %s (attempt %d/%d) — retrying in %.1fs",
                        resp.status_code,
                        url,
                        attempt,
                        self.cfg.max_retries,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
                    continue
                logger.warning("HTTP %s from %s — not retrying", resp.status_code, url)
                return None
            except Exception as exc:
                sleep_s = (self.cfg.backoff_base_seconds ** attempt) + random.uniform(0.3, 1.2)
                logger.warning(
                    "Request error on %s (attempt %d/%d): %s — retrying in %.1fs",
                    url,
                    attempt,
                    self.cfg.max_retries,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)

        logger.error("Exhausted retries for %s", url)
        return None

    def get_text(self, url: str, encoding: str = "utf-8", **kwargs: Any) -> str | None:
        """Convenience wrapper returning decoded text."""
        raw = self.get_bytes(url, **kwargs)
        if raw is None:
            return None
        return raw.decode(encoding, errors="replace")

    def get_json(self, url: str, **kwargs: Any) -> Any | None:
        """Convenience wrapper returning parsed JSON."""
        import json

        text = self.get_text(url, **kwargs)
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            logger.warning("Invalid JSON from %s: %s", url, exc)
            return None

    def warmup_cookies(self, url: str, headers: dict[str, str] | None = None) -> bool:
        """Hit a landing page once to populate session cookies (e.g., NSE/Chartink)."""
        host = urlparse(url).netloc
        if host in self._blocked_hosts:
            return False
        try:
            resp = self.session.get(
                url,
                headers=headers or {},
                timeout=self.cfg.timeout_seconds,
            )
            return resp.status_code == 200
        except Exception as exc:
            logger.debug("Cookie warmup failed for %s: %s", url, exc)
            return False
