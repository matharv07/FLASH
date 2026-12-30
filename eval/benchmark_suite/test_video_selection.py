"""Regression coverage for key-video mode's mandatory command-suite clips."""

import unittest

from run_benchmark import key_videos
from spec import REPO, load_submission
import suite


class KeyVideoTests(unittest.TestCase):
    def test_standard_keeps_command_clips_and_maximum_speed_dash(self):
        sub = load_submission(str(REPO / "submission"))
        original = suite.build(sub, "standard")
        selected = key_videos(original)
        filmed = [s for s in selected if s.video]
        self.assertEqual(len(filmed), 22)
        self.assertEqual(len([s for s in filmed if s.stage == "command_suite"]), 21)
        self.assertEqual([s.tags["frac"] for s in filmed if s.stage == "top_speed"], [1.0])
        self.assertEqual([s.key() for s in original], [s.key() for s in selected])

    def test_does_not_enable_disabled_videos(self):
        sub = load_submission(str(REPO / "submission"))
        specs = suite.build(sub, "standard", video=False)
        self.assertFalse(any(s.video for s in key_videos(specs)))


if __name__ == "__main__":
    unittest.main()
