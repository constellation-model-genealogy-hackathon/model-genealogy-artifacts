"""Regression checks for midpoint attribution and unfinished-draw forecasts."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import json

import runway


class RunwayForecast(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        override = patch.object(runway, "D", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.start = datetime(2026, 12, 5, 11, 0, tzinfo=timezone.utc)
        self.write("gpt/started.json", {"utc": self.start.isoformat()})

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def progress(self, through, durable, when):
        self.write("gpt/progress.json", {
            "phase": "trainer", "as_of": when.isoformat(),
            "completed_optimizer_updates": through, "durable_checkpoint_step": durable,
            "updates": [{"stage": "envscaler", "step": i, "policy_updates": 1,
                         "step_seconds_before_checkpoint": 540} for i in range(1, through + 1)],
        })

    def restore(self, step, when):
        self.write("overnight/recovery/running.json", {
            "dispatch": self.start.isoformat(), "utc": when.isoformat(),
            "hosts": [{"ranks": [{"rank": i, "step": step} for i in range(j, j + 8)]}
                      for j in (0, 8)],
        })

    def test_new_midpoint_cannot_reuse_step_one_restore(self):
        old = self.start + timedelta(minutes=2)
        new = self.start + timedelta(minutes=70)
        self.restore(1, old)
        self.progress(8, 8, new)
        stale = {"attempt": self.start.isoformat(), "through": 8, "timing_anchor_utc": old.isoformat()}
        row = runway.lane_estimate("gpt", stale, new)
        self.assertEqual(row["timing_anchor_utc"], new.isoformat())
        self.assertEqual(row["projection_utc"], (new + timedelta(minutes=72)).isoformat())

    def test_resume_at_actual_midpoint_uses_verified_rank_restore(self):
        restored = self.start + timedelta(minutes=3)
        self.restore(8, restored)
        self.progress(8, 8, self.start)
        row = runway.lane_estimate("gpt", {}, restored + timedelta(seconds=10))
        self.assertEqual(row["timing_anchor_utc"], restored.isoformat())
        self.assertEqual(row["anchor_source"], "matching native restore")

    def test_elapsed_draw_updates_live_projection_without_moving_anchor(self):
        self.progress(12, 8, self.start)
        row = runway.lane_estimate("gpt", {}, self.start)
        early = self.start + timedelta(minutes=4)
        self.progress(12, 8, early)
        row = runway.lane_estimate("gpt", row, early)
        self.assertEqual(row["projection_utc"], (self.start + timedelta(minutes=36)).isoformat())
        late = self.start + timedelta(minutes=20)
        self.progress(12, 8, late)
        row = runway.lane_estimate("gpt", row, late)
        self.assertEqual(row["timing_anchor_utc"], self.start.isoformat())
        self.assertEqual(row["projection_utc"], (late + timedelta(minutes=27)).isoformat())
        later = late + timedelta(minutes=2)
        row = runway.lane_estimate("gpt", row, later)
        self.assertEqual(row["projection_utc"], (later + timedelta(minutes=27)).isoformat())
        self.progress(13, 8, later)
        row = runway.lane_estimate("gpt", row, later)
        self.assertEqual(row["timing_anchor_utc"], later.isoformat())
        self.assertEqual(row["remaining_optimizer_updates"], 3)

    def test_completed_and_failed_attempts_have_no_unfinished_draw(self):
        self.progress(16, 16, self.start)
        later = self.start + timedelta(hours=1)
        row = runway.lane_estimate("gpt", {}, later)
        self.assertEqual(row["projection_utc"], self.start.isoformat())
        self.assertIsNone(row["projection_if_current_draw_finishes_now_utc"])
        self.write("overnight/worker-errors/gpt-failed.json", {"attempt": self.start.isoformat()})
        self.progress(12, 8, later)
        row = runway.lane_estimate("gpt", row, later)
        self.assertIsNone(row["projection_utc"])


if __name__ == "__main__":
    main()
