"""Scheduler tests: due-slot logic, state, lock, latest links, one stubbed end-to-end tick.

No network: the pipeline runner is stubbed to write a fake report and return rc.
"""

from __future__ import annotations

import argparse
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from pathlib import Path

from nse_calendar import IST
from scheduler import (
    RunLock,
    build_command,
    due_slot,
    load_state,
    maybe_run_due,
    newest_report,
    parse_times,
    save_state,
    slot_key,
    update_latest_links,
)

TIMES = parse_times("08:45,16:30")
MON = date(2026, 12, 21)  # trading Monday (not an NSE holiday)


def _at(day: date, hh: int, mm: int) -> datetime:
    return datetime.combine(day, time(hh, mm), tzinfo=IST)


class TestDueSlot(unittest.TestCase):
    def test_parse_times_sorts_dedupes_and_rejects_garbage(self) -> None:
        self.assertEqual(parse_times("16:30,08:45,16:30"), [time(8, 45), time(16, 30)])
        with self.assertRaises(ValueError):
            parse_times("noon")

    def test_nothing_due_before_first_slot_and_not_on_non_trading_day(self) -> None:
        self.assertIsNone(due_slot(_at(MON, 8, 0), TIMES, {"slots": {}}, is_trading=True))
        self.assertIsNone(due_slot(_at(MON, 17, 0), TIMES, {"slots": {}}, is_trading=False))

    def test_missed_slot_catches_up_and_latest_slot_wins(self) -> None:
        self.assertEqual(due_slot(_at(MON, 9, 0), TIMES, {"slots": {}}, is_trading=True), time(8, 45))
        self.assertEqual(due_slot(_at(MON, 17, 0), TIMES, {"slots": {}}, is_trading=True), time(16, 30))

    def test_done_slot_not_rerun_and_failed_slot_retries_after_window(self) -> None:
        done = {"slots": {slot_key(MON, time(16, 30)): {"status": "done", "attempts": 1}}}
        self.assertIsNone(due_slot(_at(MON, 17, 0), TIMES, done, is_trading=True))

        failed_at = _at(MON, 16, 30)
        failed = {"slots": {slot_key(MON, time(16, 30)): {
            "status": "failed", "attempts": 1, "last_attempt": failed_at.isoformat()}}}
        self.assertIsNone(due_slot(_at(MON, 16, 40), TIMES, failed, is_trading=True))  # inside 20m window
        self.assertEqual(due_slot(_at(MON, 16, 51), TIMES, failed, is_trading=True), time(16, 30))

        exhausted = {"slots": {slot_key(MON, time(16, 30)): {
            "status": "failed", "attempts": 3, "last_attempt": failed_at.isoformat()}}}
        self.assertIsNone(due_slot(_at(MON, 23, 0), TIMES, exhausted, is_trading=True))


class TestStateLockAndLinks(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="sched_test_"))

    def test_state_round_trip_and_corrupt_file_falls_back(self) -> None:
        path = self.tmp / "auto_state.json"
        save_state(path, {"slots": {"x": {"status": "done"}}})
        self.assertEqual(load_state(path)["slots"]["x"]["status"], "done")
        path.write_text("{not json", encoding="utf-8")
        self.assertEqual(load_state(path), {"slots": {}})

    def test_lock_blocks_second_holder_and_release_frees_it(self) -> None:
        lock_path = self.tmp / "auto.lock"
        a, b = RunLock(lock_path), RunLock(lock_path)
        self.assertTrue(a.acquire())
        self.assertFalse(b.acquire())
        a.release()
        self.assertTrue(b.acquire())
        b.release()
        self.assertFalse(lock_path.exists())

    def test_latest_links_point_at_newest_report(self) -> None:
        old = self.tmp / "equity_report_2026-12-18.html"
        new = self.tmp / "equity_report_2026-12-21.html"
        old.write_text("old", encoding="utf-8")
        new.write_text("new", encoding="utf-8")
        new.with_suffix(".md").write_text("md", encoding="utf-8")
        old.touch()
        import os
        os.utime(old, (1_000_000, 1_000_000))
        self.assertEqual(newest_report(self.tmp), new)
        made = update_latest_links(self.tmp, new)
        self.assertEqual((self.tmp / "latest.html").resolve(), new.resolve())
        self.assertIn(self.tmp / "latest.md", made)


class TestStubbedRun(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="sched_run_"))
        self.args = argparse.Namespace(
            python="python3", universe="nifty50", demo=False, extra=[],
            times="16:30", retry_minutes=20, max_attempts=3, timeout_minutes=5,
            ignore_calendar=True, state_file=self.tmp / "state.json",
            lock_file=self.tmp / "auto.lock", report_dir=self.tmp / "reports",
        )
        self.args.report_dir.mkdir(parents=True)

    def _fake_pipeline(self, rc: int):
        def runner(cmd, log_path, timeout_minutes):
            self.assertEqual(cmd[:3], ["python3", "main.py", "--strict"])
            report = self.args.report_dir / f"equity_report_{date.today().isoformat()}.html"
            report.write_text("<html>fake</html>", encoding="utf-8")
            report.with_suffix(".md").write_text("# fake", encoding="utf-8")
            return rc
        return runner

    def test_command_includes_universe_demo_and_passthrough(self) -> None:
        cmd = build_command("py", "nifty100", True, ["--db-url", "sqlite:////tmp/x.db"])
        self.assertEqual(cmd, ["py", "main.py", "--strict", "--universe", "nifty100",
                               "--demo", "--db-url", "sqlite:////tmp/x.db"])

    def test_due_tick_runs_once_then_state_prevents_rerun(self) -> None:
        # Force "due" by seeding now-relative state: ignore_calendar=True + slot in the past today.
        self.args.times = "00:01"
        rc1 = maybe_run_due(self.args, runner=self._fake_pipeline(0))
        self.assertEqual(rc1, 0)
        state = load_state(self.args.state_file)
        key = slot_key(datetime.now(IST).date(), time(0, 1))
        self.assertEqual(state["slots"][key]["status"], "done")
        self.assertTrue((self.args.report_dir / "latest.html").exists())

        calls = []
        rc2 = maybe_run_due(self.args, runner=lambda *a: calls.append(a) or 0)
        self.assertEqual(rc2, 0)
        self.assertEqual(calls, [], "Completed slot must not run again today")


if __name__ == "__main__":
    unittest.main()
