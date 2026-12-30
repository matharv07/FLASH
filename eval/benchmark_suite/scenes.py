"""Benchmark scenes, generated on demand (scene XMLs are gitignored, so nothing is assumed
to exist on a fresh clone).

Every terrain is a corridor along +x that starts after a 3 m flat spawn pad and runs past
the 100 m mark, so "time to 100 m" is measurable on every terrain, not just on flat.
Scenes are written next to the robot MJCF (its <include> / meshdir resolve relative to
it) as ``scene_bench_<key>.xml``; a file is only rewritten when its content changes, so
concurrent benchmark runs do not race on identical scenes.

Keys: world_grass|world_desert|world_mud[_s<seed>] (full outdoor worlds, scripts/_worlds.py),
flat, blocks10, blocks12, blocks10_s<seed>, curbs, domes10, field, field_rough,
course, hills<deg> (repeated up / plateau / down / flat slopes), longhills<deg> (one 30 m up ramp,
plateau, 30 m down ramp), stairs_h<cm> (continuous ascending
stairs, outside the operating envelope).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from spec import SCRIPTS, XMLS

sys.path.insert(0, str(SCRIPTS))
import _scene_builder as sb  # noqa: E402
import _terrain_scenes as ts  # noqa: E402
import _worlds  # noqa: E402
import terrain_worlds  # noqa: E402

PAD = ts.SPAWN_PAD          # 3 m flat run-up
LENGTH = 112.0              # corridor length: obstacles from x=3 to x=115 (past the 100 m mark)
X1 = PAD + LENGTH

DESCRIPTIONS = {
    "flat": "infinite flat plane",
    "blocks10": "sharp boxes 4-10 cm, random footprint/yaw, 55% fill (seed 0)",
    "blocks12": "sharp boxes 4-12 cm (seed 0)",
    "curbs": "full-width curb ladder 4-6-8-10-12 cm, repeated (step up and down)",
    "domes10": "half-buried spheres up to 10 cm",
    "field": "football-field heightfield (long undulation + fine roughness)",
    "field_rough": "worn pitch: undulation + 3-5 cm ruts/clumps",
    "course": "repeating domes -> blocks 4-10 cm -> curbs 6/8/10 cm",
    "w11_rocks": "W11 Mixed rock field (Hard): clustered stones 2.5-5 cm",
    "w14_ballast": "W14 Railway ballast (Hard): dense gravel heightfield with angular stones, mu=0.88",
    "w15_mud": "W15 Uneven mud (Hard): variable depth depressions (<5 cm) with water surface, mu=0.25",
    "w18_passage": "W18 Valley passage (Hard): sinuous dirt corridor with raised sides and scattered rocks",
    "w19_pits": "W19 Grassland pits (Hard): rolling grass with large shallow pits and dense bumps",
    "w20_bunkers": "W20 Sand bunkers (Hard): rolling grass with sand bunker hollows and irregular mounds",
    "football_field": "FIFA regulation football field with roughness, 10m hill climb, stony path & obstacles",
    "football_field_24": "Football field 24m corridor with roughness, 10m hill climb, stony path & obstacles",
}


CMDSUITE_XML = """<mujoco model="dhav1w_command_suite">
  <include file="dhav1w.xml"/>
  <statistic center="0 0 0.2" extent="1.2"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane" contype="1" conaffinity="1"/>
  </worldbody>
</mujoco>
"""   # checker floor + sky: the ground moves visibly under the static camera (from the command_suite_flat.xml of the
      # rudraksh branch)

DESCRIPTIONS["cmdsuite"] = "checker floor for the command-suite videos"
DESCRIPTIONS.update({key: value[2] for key, value in terrain_worlds.WORLDS.items()})


def _build(key: str) -> str:
    name = f"scene_bench_{key}"
    if key in terrain_worlds.WORLDS:
        return terrain_worlds.build(key)
    if key in ("w11_rocks", "w14_ballast", "w15_mud", "w18_passage", "w19_pits", "w20_bunkers"):
        import _world_scenes
        return _world_scenes.build(key)
    if key == "football_field":
        import mujoco
        import xterra_loco.mjlab.worlds.football_field as ff
        spec = mujoco.MjSpec.from_file(str(XMLS / "dhav1w.xml"))
        ff.build_football_field_spec(spec)
        return spec.to_xml()
    if key == "football_field_24":
        import mujoco
        import xterra_loco.mjlab.worlds.football_field_24 as ff24
        spec = mujoco.MjSpec.from_file(str(XMLS / "dhav1w.xml"))
        ff24.build_football_field_spec(spec)
        return spec.to_xml()
    if key == "cmdsuite":
        return CMDSUITE_XML
    if key.startswith("world_"):
        return _world(key)[0]
    if key == "flat":
        return sb.build_flat_scene()
    if key.startswith("blocks"):
        h, _, seed = key[len("blocks"):].partition("_s")
        rng = np.random.default_rng(int(seed) if seed else 0)
        return ts._wrap(name, ts.blocks_geoms(PAD, X1, 0.04, int(h) / 100.0, rng))
    if key == "curbs":
        ladder = [0.04, 0.06, 0.08, 0.10, 0.12]
        n = int(np.ceil(LENGTH / (6.0 * len(ladder)))) + 1
        xml, _ = ts.curbs_geoms(PAD + 2.0, ladder * n)
        return ts._wrap(name, xml)
    if key.startswith("domes"):
        rng = np.random.default_rng(0)
        return ts._wrap(name, ts.domes_geoms(PAD, X1, int(key[5:]) / 100.0, rng))
    if key == "field":
        asset, geom, _ = ts.field_hfield(np.random.default_rng(0), x0=PAD, length=LENGTH)
        return ts._wrap(name, geom, assets=asset)
    if key == "field_rough":
        asset, geom, _ = ts.field_hfield(np.random.default_rng(0), x0=PAD, length=LENGTH, res=0.05,
                                         amp_long=0.05, amp_fine=0.035, amp_rut=0.025, name="field_rough")
        return ts._wrap(name, geom, assets=asset)
    if key == "course":
        rng = np.random.default_rng(0)
        body, x, k = "", PAD, 0
        while x < X1:
            body += ts.domes_geoms(x, x + 15.0, 0.06, rng, prefix=f"cdome{k}")
            body += ts.blocks_geoms(x + 17.0, x + 32.0, 0.04, 0.10, rng, prefix=f"cblock{k}")
            curbs, x = ts.curbs_geoms(x + 34.0, [0.06, 0.08, 0.10], prefix=f"ccurb{k}")
            body += curbs
            k += 1
        return ts._wrap(name, body)
    if key.startswith(("hills", "longhills")):
        asset, geom = _hills(key, name)
        return ts._wrap(name, geom, assets=asset)
    if key.startswith("stairs_h"):
        h = int(key[len("stairs_h"):]) / 100.0
        return sb.build_stairs_scene(step_height=h, step_run=0.20, width=2 * ts.HALF_WIDTH,
                                     n_steps=int(LENGTH / 0.20), start_x=PAD)
    raise ValueError(f"unknown scene key {key!r}")


HILL_RAMP, HILL_TOP, HILL_FLAT = 8.0, 6.0, 6.0   # [m] short hills: ramp run, plateau, flat valley
LONG_LEAD, LONG_RAMP, LONG_TOP = 12.0, 30.0, 14.0  # long hills: flat run-up, ramp run, plateau


def _hill_profile(key: str):
    """Breakpoints (x from the start of the heightfield, relative height 0..1) of a hill scene.
    hills<deg>: up over 8 m, 6 m plateau, down over 8 m, 6 m flat, repeated (28 m period).
    longhills<deg>: 12 m flat run-up, ONE up ramp of 30 m, 14 m plateau, down over 30 m, flat to the end,
    so the speed has time to settle on the slope (8 deg: 4.2 m rise, 15 deg: 8.0 m)."""
    if key.startswith("longhills"):
        deg = int(key[len("longhills"):])
        a = LONG_LEAD
        pts = [(0.0, 0.0), (a, 0.0), (a + LONG_RAMP, 1.0), (a + LONG_RAMP + LONG_TOP, 1.0),
               (a + 2 * LONG_RAMP + LONG_TOP, 0.0), (LENGTH, 0.0)]
        return deg, LONG_RAMP, lambda x: np.interp(x, [q[0] for q in pts], [q[1] for q in pts])
    deg = int(key[len("hills"):])
    period = 2 * HILL_RAMP + HILL_TOP + HILL_FLAT

    def z(x):
        u = np.mod(x, period)
        return np.where(u < HILL_RAMP, u / HILL_RAMP,
                        np.where(u < HILL_RAMP + HILL_TOP, 1.0,
                                 np.where(u < 2 * HILL_RAMP + HILL_TOP, 1.0 - (u - HILL_RAMP - HILL_TOP) / HILL_RAMP, 0.0)))
    return deg, HILL_RAMP, z


def _hills(key: str, name: str, res: float = 0.05) -> tuple[str, str]:
    """Slopes along the corridor (see _hill_profile); sharp crest and sag edges, as a real ramp has.
    Heightfield across the full corridor width."""
    deg, ramp, z = _hill_profile(key)
    x = np.arange(0.0, LENGTH, res)
    rise = ramp * np.tan(np.radians(deg))
    ny = int(2 * ts.HALF_WIDTH / res)
    elev = np.tile(z(x)[None, :], (ny, 1))
    vals = " ".join(f"{v:.4f}" for v in elev.ravel())
    asset = (f'    <hfield name="{name}_hf" nrow="{ny}" ncol="{len(x)}" '
             f'size="{LENGTH / 2:.3f} {ts.HALF_WIDTH:.3f} {rise:.4f} 0.05" elevation="{vals}"/>\n')
    geom = (f'    <geom name="{name}_hills" type="hfield" hfield="{name}_hf" pos="{PAD + LENGTH / 2:.3f} 0 0" '
            f'rgba="0.55 0.5 0.42 1" contype="1" conaffinity="1"/>\n')
    return asset, geom


_WORLD_CACHE: dict = {}


def _world(key: str):
    """(xml, surface map) for ``world_<name>[_s<seed>]``."""
    if key not in _WORLD_CACHE:
        w, _, seed = key[len("world_"):].partition("_s")
        _WORLD_CACHE[key] = _worlds.build(w, XMLS, seed=int(seed or 0))
    return _WORLD_CACHE[key]


_ENSURED: set[str] = set()


def _is_ready(key: str, path: Path) -> bool:
    if not path.exists():
        return False
    if key in terrain_worlds.WORLDS and not terrain_worlds.ready(key):
        return False
    if key.startswith("world_") and not path.with_suffix(".surface.npz").exists():
        return False
    return True


def mark_ensured(keys) -> None:
    """Record scenes already written to disk (e.g. by a parallel pre-build in other processes) so a
    later ``ensure()`` in THIS process returns immediately instead of regenerating the XML. The
    on-disk guard in ``ensure`` still rebuilds anything that is marked but actually missing."""
    _ENSURED.update(keys)


def ensure(key: str) -> Path:
    """Path to the scene for ``key``, (re)writing it only if missing or changed. Worlds also get
    their surface map ``scene_bench_<key>.surface.npz`` (sim2sim loads it automatically)."""
    path = XMLS / f"scene_bench_{key}.xml"
    if key in _ENSURED and _is_ready(key, path):
        return path
    xml = _build(key)
    if key.startswith("world_"):
        smap = _world(key)[1]
        sp = path.with_suffix(".surface.npz")
        tmp = path.with_suffix(f".tmp{np.random.randint(1 << 30)}.npz")
        np.savez_compressed(tmp, **smap)
        tmp.replace(sp)
    if not path.exists() or path.read_text() != xml:
        tmp = path.with_suffix(f".tmp{np.random.randint(1 << 30)}")
        tmp.write_text(xml)
        tmp.replace(path)
    _ENSURED.add(key)
    return path


def describe(key: str) -> str:
    if key.startswith("world_"):
        w, _, sd = key.partition("_s") if key.count("_") > 1 else (key, "", "")
        return _worlds.DESCRIPTIONS.get(w, key) + (f" (seed {sd})" if sd else "")
    if key in DESCRIPTIONS:
        return DESCRIPTIONS[key]
    if key.startswith("blocks") and "_s" in key:
        h, _, s = key[6:].partition("_s")
        return f"sharp boxes 4-{h} cm, terrain seed {s}"
    if key.startswith("longhills"):
        return (f"long hills: 12 m flat, one {key[9:]} deg up ramp over 30 m, 14 m plateau, down over 30 m, flat")
    if key.startswith("hills"):
        return (f"repeated hills: up a {key[5:]} deg slope over 8 m, 6 m plateau, down over 8 m, 6 m flat "
                f"(sharp crests)")
    if key.startswith("stairs_h"):
        return f"continuous ascending stairs, {key[8:]} cm rise / 20 cm tread"
    return key
