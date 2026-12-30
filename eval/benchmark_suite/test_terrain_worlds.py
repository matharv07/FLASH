"""Run with: python -m unittest discover -s benchmark -p test_terrain_worlds.py."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import scenes
import suite
from spec import load_submission, REPO
from terrain_worlds import WORLDS, _add_runout, _simplify_gravel_visual


class TerrainWorldTests(unittest.TestCase):
    def test_visual_simplification_keeps_physics_unchanged(self):
        import numpy as np
        root = ET.fromstring('''<mujoco><asset>
          <hfield name="env26_visual_hf" size="2 2 0.24 0.25" nrow="5" ncol="5"/>
          <hfield name="collision" size="2 2 0.24 0.25" nrow="5" ncol="5"/>
          </asset><worldbody><geom name="track_visual_surface" type="hfield"
          hfield="env26_visual_hf" pos="2 0 -0.1" contype="0"/>
          <geom name="tile" type="hfield" hfield="collision" pos="2 0 -0.1" friction="0.43 0.015 0.005"/>
          </worldbody></mujoco>''')
        data = " ".join(str(v / 24) for v in range(25))
        for field in root.find("asset").findall("hfield"):
            field.set("elevation", data)
        before_field = ET.tostring(root.find("asset/hfield[@name='collision']"))
        before_geom = ET.tostring(root.find("worldbody/geom[@name='tile']"))
        _simplify_gravel_visual(root)
        self.assertEqual(before_field, ET.tostring(root.find("asset/hfield[@name='collision']")))
        self.assertEqual(before_geom, ET.tostring(root.find("worldbody/geom[@name='tile']")))
        field = root.find("asset/hfield[@name='env26_visual_hf']")
        self.assertEqual((field.get("nrow"), field.get("ncol")), ("2", "2"))
        np.testing.assert_allclose(np.fromstring(field.get("elevation"), sep=" "), [0, 4 / 24, 20 / 24, 1])

    def test_runout_matches_raised_sloping_boundary_and_friction(self):
        root = ET.fromstring('''<mujoco><asset>
          <hfield name="edge" size="2 3 0.7 0.25" nrow="3" ncol="2" elevation="0 0.3 0.4 0.6 0.8 1"/>
          </asset><worldbody><geom name="tile" type="hfield" hfield="edge" pos="118 0 1.2"
          friction="0.43 0.015 0.005" contype="1" priority="2"/></worldbody></mujoco>''')
        _add_runout(root)
        field = root.find("asset").findall("hfield")[-1]
        geom = root.find("worldbody").findall("geom")[-1]
        import numpy as np
        norm = np.fromstring(field.get("elevation"), sep=" ")
        size = np.fromstring(field.get("size"), sep=" ")
        pos = np.fromstring(geom.get("pos"), sep=" ")
        np.testing.assert_allclose(pos[2] + size[2] * norm, [1.41, 1.41, 1.62, 1.62, 1.9, 1.9])
        self.assertEqual(pos[0], 620)
        self.assertEqual(size[0], 500)
        self.assertEqual(geom.get("friction"), "0.43 0.015 0.005")
        self.assertEqual(geom.get("priority"), "2")

    def test_worlds_are_scored_once_in_every_profile(self):
        sub = load_submission(str(REPO / "submission"))
        for profile in suite.PROFILES:
            for video in (True, False):
                specs = suite.build(sub, profile, stages=["obstacles"], video=video)
                self.assertEqual(len({s.rid for s in specs}), len(specs))
                for key in WORLDS:
                    selected = [s for s in specs if s.scene == key]
                    self.assertEqual(len(selected), 1)
                    spec = selected[0]
                    self.assertTrue(spec.autopilot)
                    self.assertTrue(spec.tags["dash"])
                    self.assertEqual(spec.cmd, (sub.vx_max, 0, 0))
                    self.assertEqual(spec.seed, 0)
                    self.assertEqual(spec.video, video)
                    self.assertEqual(spec.duration, suite.world_duration(sub.vx_max))
                    self.assertGreaterEqual(spec.duration, 100 / sub.vx_max)
                    self.assertNotEqual(scenes.describe(key), key)

    def test_other_stages_do_not_gain_world_runs(self):
        sub = load_submission(str(REPO / "submission"))
        specs = suite.build(sub, "quick", stages=["stand", "top_speed"], video=False)
        self.assertFalse(any(s.scene in WORLDS for s in specs))

    def test_missing_texture_invalidates_scene_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for key in WORLDS:
                scene = root / f"scene_bench_{key}.xml"
                scene.write_text("<mujoco/>")
                with patch("terrain_worlds.XMLS", root):
                    self.assertFalse(scenes._is_ready(key, scene))
                    texture = root / f"scene_bench_{key}_albedo.png"
                    texture.touch()
                    self.assertTrue(scenes._is_ready(key, scene))


if __name__ == "__main__":
    unittest.main()
