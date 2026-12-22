"""Automatic calculation + report generation for Marc 5.

Runs the existing pipeline (`main.py`: ETL -> Gate A -> analysis/ranking -> Gate B ->
HTML/Markdown report) on a schedule with no manual invocation:

    python3 scheduler.py                 # daemon: run at each slot, trading days only
    python3 scheduler.py --once          # run only if a slot is due (cron/systemd-timer)
    python3 scheduler.py --now           # force one run now (ignores calendar/slots)
    python3 scheduler.py --status        # next run, last runs, latest report
    python3 scheduler.py --install       # install+enable systemd user service (auto on boot)
    python3 scheduler.py --uninstall

Slots default to 08:45 (pre-market, prior-session anchor) and 16:30 IST (post-close),
NSE trading days only (weekends/NSE holidays from data/nse_holidays.json are skipped).
Each slot runs at most once per trading day; a missed slot is caught up on next start.
Failed runs retry after --retry-minutes, up to --max-attempts per slot. Concurrent runs
are prevented with a PID lock file. Extra flags after `--` are forwarded to main.py,
e.g. `python3 scheduler.py --demo -- --db-url sqlite:////tmp/x.db`.
State lives in logs/auto_state.json; every run's stdout goes to logs/auto_<date>.log.
Stdlib only — no new dependency.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import time as time_mod
from datetime import date, datetime, time, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from nse_calendar import IST, is_nse_trading_day, now_ist  # noqa: E402

SERVICE_NAME = "marc5-auto"
DEFAULT_TIMES = "08:45,16:30"
log = logging.getLogger("scheduler")


# --- pure scheduling logic (unit-tested) -------------------------------------------------

def parse_times(spec: str) -> list[time]:
    out: list[time] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            hh, mm = part.split(":")
            out.append(time(int(hh), int(mm)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid --times entry {part!r} (want HH:MM, IST)") from exc
    if not out:
        raise ValueError("--times must contain at least one HH:MM slot")
    return sorted(set(out))


def slot_key(day: date, slot: time) -> str:
    return f"{day.isoformat()}T{slot.hour:02d}:{slot.minute:02d}"


def due_slot(now: datetime, times: list[time], state: dict, *, is_trading: bool,
             retry_minutes: int = 20, max_attempts: int = 3) -> time | None:
    """Latest slot today that is due (missed slots catch up), or None."""
    if not is_trading or not times:
        return None
    past = [t for t in times if t <= now.time()]
    if not past:
        return None
    slot = max(past)
    rec = (state.get("slots") or {}).get(slot_key(now.date(), slot))
    if rec:
        if rec.get("status") in ("done", "done_audit_failed"):
            return None
        if int(rec.get("attempts", 0)) >= max_attempts:
            return None
        last = rec.get("last_attempt")
        if last:
            try:
                if now - datetime.fromisoformat(last) < timedelta(minutes=retry_minutes):
                    return None
            except ValueError:
                pass
    return slot


def next_run(now: datetime, times: list[time], state: dict, *,
             ignore_calendar: bool = False, retry_minutes: int = 20, max_attempts: int = 3) -> datetime | None:
    """Next datetime a run will fire (today's remaining slot, a pending retry, or next trading day)."""
    times = sorted(times)
    for offset in range(0, 11):
        day = now.date() + timedelta(days=offset)
        trading = ignore_calendar or is_nse_trading_day(day)
        if not trading:
            continue
        if offset == 0:
            due = due_slot(now, times, state, is_trading=True,
                           retry_minutes=retry_minutes, max_attempts=max_attempts)
            if due is not None:
                return now  # due immediately (catch-up or retry window elapsed)
            for t in times:
                if t > now.time():
                    return datetime.combine(day, t, tzinfo=IST)
        else:
            return datetime.combine(day, times[0], tzinfo=IST)
    return None


# --- state / lock / latest-report links ----------------------------------------------------

def load_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("slots", {})
            return data
    except (OSError, ValueError):
        pass
    return {"slots": {}}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


class RunLock:
    """PID lock file: refuses to start while another live process holds it; reclaims stale locks."""

    _held: set[str] = set()  # paths held by this process (same-pid double-acquire guard)

    def __init__(self, path: Path) -> None:
        self.path = path
        self.acquired = False

    def acquire(self) -> bool:
        if str(self.path) in RunLock._held:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                self.acquired = True
                RunLock._held.add(str(self.path))
                return True
            except FileExistsError:
                try:
                    pid = int(self.path.read_text(encoding="utf-8").strip() or "0")
                except (OSError, ValueError):
                    pid = 0
                if pid and pid != os.getpid():
                    try:
                        os.kill(pid, 0)
                        return False  # holder alive
                    except ProcessLookupError:
                        pass  # stale — reclaim below
                    except PermissionError:
                        return False
                self.path.unlink(missing_ok=True)
        return False

    def release(self) -> None:
        if self.acquired:
            self.acquired = False
            RunLock._held.discard(str(self.path))
            try:
                if int(self.path.read_text(encoding="utf-8").strip() or "0") == os.getpid():
                    self.path.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass


def newest_report(report_dir: Path, started_at: float | None = None) -> Path | None:
    htmls = sorted(report_dir.glob("equity_report_*.html"), key=lambda p: p.stat().st_mtime) if report_dir.exists() else []
    fresh = [p for p in htmls if started_at is None or p.stat().st_mtime >= started_at - 2]
    return (fresh or htmls or [None])[-1] if (fresh or htmls) else None


def update_latest_links(report_dir: Path, html_path: Path) -> list[Path]:
    """Point reports/latest.html (+ .md twin) at the newest report. Symlink, copy fallback."""
    made: list[Path] = []
    pairs = [(report_dir / "latest.html", html_path)]
    md_src = html_path.with_suffix(".md")
    if md_src.exists():
        pairs.append((report_dir / "latest.md", md_src))
    for link, src in pairs:
        try:
            link.unlink(missing_ok=True)
            link.symlink_to(src.name)
        except OSError:
            try:
                link.write_bytes(src.read_bytes())
            except OSError:
                continue
        made.append(link)
    return made


# --- pipeline execution --------------------------------------------------------------------

def build_command(python: str, universe: str, demo: bool, extra: list[str]) -> list[str]:
    cmd = [python, "main.py", "--strict", "--universe", universe]
    if demo:
        cmd.append("--demo")
    return cmd + list(extra)


def _default_runner(cmd: list[str], log_path: Path, timeout_minutes: int) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {now_ist().strftime('%Y-%m-%d %H:%M:%S IST')} | {' '.join(shlex.quote(c) for c in cmd)} ===\n")
        fh.flush()
        try:
            proc = subprocess.run(cmd, cwd=BASE_DIR, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=timeout_minutes * 60, check=False)
            return int(proc.returncode)
        except subprocess.TimeoutExpired:
            fh.write(f"TIMEOUT after {timeout_minutes} min\n")
            return -1
        except OSError as exc:
            fh.write(f"LAUNCH FAILED: {exc}\n")
            return -1


def run_once(args: argparse.Namespace, *, slot_label: str, runner=None) -> int:
    """Run the pipeline once under the lock; record the outcome in state. Returns pipeline rc."""
    runner = runner or _default_runner
    state_path: Path = args.state_file
    state = load_state(state_path)
    rec = state["slots"].setdefault(slot_label, {"status": "running", "attempts": 0})
    rec["attempts"] = int(rec.get("attempts", 0)) + 1
    rec["last_attempt"] = now_ist().isoformat(timespec="seconds")
    rec.pop("finished_at", None)
    save_state(state_path, state)

    lock = RunLock(args.lock_file)
    if not lock.acquire():
        rec.update(status="skipped_locked", finished_at=now_ist().isoformat(timespec="seconds"))
        save_state(state_path, state)
        log.warning("Another run is in progress (%s) — skipping %s.", args.lock_file, slot_label)
        return 3
    started = time_mod.time()
    try:
        cmd = build_command(args.python, args.universe, bool(args.demo), list(args.extra or []))
        log_path = BASE_DIR / "logs" / f"auto_{now_ist().date().isoformat()}.log"
        log.info("Running slot %s: %s", slot_label, " ".join(shlex.quote(c) for c in cmd))
        rc = runner(cmd, log_path, int(args.timeout_minutes))
    except Exception as exc:  # subprocess errors are handled in runner; this guards stubs/races
        log.exception("Pipeline launch failed: %s", exc)
        rc = -1
    finally:
        lock.release()

    report_dir: Path = args.report_dir
    report = newest_report(report_dir, started_at=started)
    finished = now_ist().isoformat(timespec="seconds")
    # --strict: rc 2 = Gate B FAILED_AUDIT but the report WAS generated — don't retry identical math.
    if rc == 0:
        rec.update(status="done", rc=rc, finished_at=finished)
    elif rc == 2 and report is not None:
        rec.update(status="done_audit_failed", rc=rc, finished_at=finished)
    else:
        rec.update(status="failed", rc=rc, finished_at=finished)
    if report is not None and rec["status"] != "failed":
        rec["report"] = str(report)
        update_latest_links(report_dir, report)
    save_state(state_path, state)
    log.info("Slot %s finished rc=%s status=%s report=%s", slot_label, rc, rec["status"], report)
    return rc


def maybe_run_due(args: argparse.Namespace, *, runner=None) -> int:
    """Daemon/timer tick: run the due slot if any. Returns pipeline rc, or 0 when nothing due."""
    now = now_ist()
    ignore_cal = bool(args.ignore_calendar or args.demo)
    trading = ignore_cal or is_nse_trading_day(now.date())
    state = load_state(args.state_file)
    slot = due_slot(now, parse_times(args.times), state, is_trading=trading,
                    retry_minutes=int(args.retry_minutes), max_attempts=int(args.max_attempts))
    if slot is None:
        return 0
    return run_once(args, slot_label=slot_key(now.date(), slot), runner=runner)


# --- systemd user service install -----------------------------------------------------------

def _venv_python() -> str:
    venv_py = BASE_DIR / ".venv" / "bin" / "python"
    return str(venv_py) if venv_py.exists() else sys.executable


def unit_text(args: argparse.Namespace) -> str:
    forwarded = ["--times", args.times, "--universe", args.universe, "--tick-seconds", str(args.tick_seconds)]
    if args.demo:
        forwarded.append("--demo")
    tail = list(args.extra or [])
    env_line = f"EnvironmentFile=-{BASE_DIR / '.env'}\n" if (BASE_DIR / ".env").exists() else ""
    return (
        "[Unit]\n"
        "Description=Marc 5 automatic calculation & report generation (scheduler.py)\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={BASE_DIR}\n"
        f"{env_line}"
        f"ExecStart={shlex.join([args.python, str(BASE_DIR / 'scheduler.py'), *forwarded, *(['--'] + tail if tail else [])])}\n"
        "Restart=on-failure\nRestartSec=30\n\n"
        "[Install]\nWantedBy=default.target\n"
    )


def _unit_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / f"{SERVICE_NAME}.service"


def install(args: argparse.Namespace) -> int:
    args.python = _venv_python()
    path = _unit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(unit_text(args), encoding="utf-8")
    print(f"Wrote {path}")
    if not Path("/usr/bin/systemctl").exists() and not _which("systemctl"):
        print("systemctl not found — install the unit manually (see above) or use cron: scheduler.py --once")
        return 1
    for cmd in (["systemctl", "--user", "daemon-reload"],
                ["systemctl", "--user", "enable", "--now", f"{SERVICE_NAME}.service"]):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"{' '.join(cmd)} failed:\n{proc.stdout}{proc.stderr}", file=sys.stderr)
            print("Retry manually: " + " && ".join(" ".join(c) for c in
                  (["systemctl", "--user", "daemon-reload"], ["systemctl", "--user", "enable", "--now", f"{SERVICE_NAME}.service"])))
            return 1
    print(f"{SERVICE_NAME}.service enabled and started. Check: systemctl --user status {SERVICE_NAME}")
    print(f"Logs: {BASE_DIR / 'logs' / 'scheduler.log'} | Status: {args.python} scheduler.py --status")
    return 0


def _which(name: str) -> bool:
    return any((Path(d) / name).exists() for d in os.environ.get("PATH", "").split(os.pathsep) if d)


def uninstall() -> int:
    path = _unit_path()
    if _which("systemctl"):
        subprocess.run(["systemctl", "--user", "disable", "--now", f"{SERVICE_NAME}.service"], capture_output=True)
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
    path.unlink(missing_ok=True)
    print(f"Removed {path} and disabled {SERVICE_NAME}.service (state/reports kept).")
    return 0


# --- CLI ------------------------------------------------------------------------------------

def print_status(args: argparse.Namespace) -> int:
    now = now_ist()
    state = load_state(args.state_file)
    times = parse_times(args.times)
    nxt = next_run(now, times, state, ignore_calendar=bool(args.ignore_calendar or args.demo),
                   retry_minutes=int(args.retry_minutes), max_attempts=int(args.max_attempts))
    report = newest_report(args.report_dir)
    print(f"Now (IST):     {now.strftime('%Y-%m-%d %H:%M')} | NSE trading day: {is_nse_trading_day(now.date())}")
    print(f"Slots (IST):   {', '.join(f'{t.hour:02d}:{t.minute:02d}' for t in times)}")
    print(f"Next run:      {nxt.strftime('%Y-%m-%d %H:%M IST') if nxt else 'none scheduled in next 10 days'}")
    print(f"Latest report: {report if report else 'none yet — ' + str(args.python) + ' scheduler.py --now'}")
    slots = state.get("slots") or {}
    for key in sorted(slots)[-5:]:
        r = slots[key]
        print(f"  {key}: status={r.get('status')} attempts={r.get('attempts')} rc={r.get('rc')} report={r.get('report', '—')}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scheduler", description="Marc 5 automatic calculation & report generation")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--daemon", action="store_true", help="Continuous loop (default; used by systemd service).")
    mode.add_argument("--once", action="store_true", help="Run only if a slot is due, then exit (cron/systemd-timer).")
    mode.add_argument("--now", action="store_true", help="Force one pipeline run immediately, ignoring calendar/slots.")
    mode.add_argument("--status", action="store_true", help="Show next run, recent runs and latest report.")
    mode.add_argument("--install", action="store_true", help="Install + enable systemd user service (starts now, on boot).")
    mode.add_argument("--uninstall", action="store_true", help="Disable + remove the systemd user service.")
    p.add_argument("--times", default=DEFAULT_TIMES, help="Daily IST slots HH:MM, comma-sep (default: 08:45,16:30).")
    p.add_argument("--tick-seconds", type=int, default=30, help="Daemon wake interval seconds (default: 30).")
    p.add_argument("--retry-minutes", type=int, default=20, help="Minutes before retrying a failed slot (default: 20).")
    p.add_argument("--max-attempts", type=int, default=3, help="Max attempts per slot per day (default: 3).")
    p.add_argument("--timeout-minutes", type=int, default=90, help="Kill a pipeline run after N minutes (default: 90).")
    p.add_argument("--universe", default="nifty50", help="Forwarded to main.py (default: nifty50).")
    p.add_argument("--demo", action="store_true", help="Forward --demo to main.py (offline SAMPLE_* fixtures; ignores calendar).")
    p.add_argument("--ignore-calendar", action="store_true", help="Run on weekends/holidays too (default: trading days only).")
    p.add_argument("--python", default=None, help="Python binary for main.py (default: current interpreter, or .venv on --install).")
    p.add_argument("--state-file", type=Path, default=BASE_DIR / "logs" / "auto_state.json")
    p.add_argument("--lock-file", type=Path, default=BASE_DIR / "logs" / "auto.lock")
    p.add_argument("--report-dir", type=Path, default=BASE_DIR / "reports")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="Main.py args after `--`, e.g. -- --db-url sqlite:////tmp/x.db")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.extra = [a for a in (args.extra or []) if a != "--"]
    args.python = args.python or sys.executable
    try:
        parse_times(args.times)
    except ValueError as exc:
        parser.error(str(exc))

    log_dir = BASE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(log_dir / "scheduler.log", encoding="utf-8")], force=True)

    if args.status:
        return print_status(args)
    if args.install:
        return install(args)
    if args.uninstall:
        return uninstall()
    if args.now:
        now = now_ist()
        return run_once(args, slot_label=f"{now.date().isoformat()}Tmanual-{now:%H:%M:%S}")
    if args.once:
        return maybe_run_due(args)

    tick = max(5, int(args.tick_seconds))
    log.info("Marc 5 scheduler daemon started | slots=%s IST | tick=%ss | state=%s (Ctrl+C to stop)", args.times, tick, args.state_file)
    try:
        while True:
            try:
                maybe_run_due(args)
            except Exception as exc:  # a bad tick must never kill the daemon
                log.exception("Scheduler cycle failed (continuing): %s", exc)
            time_mod.sleep(tick)
    except KeyboardInterrupt:
        log.info("Scheduler stopped by user.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
