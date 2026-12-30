"""Adapt the standalone stability-check terrains to the benchmark robot scene."""

from importlib import import_module
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from spec import REPO, XMLS

WORLDS = {
    "ramp_rough_25": (25, "env25_ramp_rough_track", "Alternating ramps and rough grass, tiled friction 0.4-1.2"),
    "gravel_slab_26": (26, "env26_gravel_slab_track", "Compacted gravel and angular stone slabs up to 5 cm"),
    "continuous_ramps_27": (27, "env27_continuous_ramps_track", "Continuous up/down ramps with multi-friction grass"),
    "winding_gravel_28": (28, "env28_winding_gravel_road", "Winding gravel road with ramps, dips and grassy shoulders"),
}


def _add_runout(root: ET.Element) -> None:
    """Extrude the final collision-tile edges so post-finish driving stays safe.

    Unlike a plane at z=0, this matches every boundary vertex even when the
    track ends on a raised plateau or has a lateral slope.
    """
    asset, body = root.find("asset"), root.find("worldbody")
    fields = {h.get("name"): h for h in asset.findall("hfield")}
    tiles = []
    for geom in body.findall("geom"):
        if geom.get("type") != "hfield" or geom.get("contype", "1") == "0":
            continue
        field = fields[geom.get("hfield")]
        size = np.fromstring(field.get("size"), sep=" ")
        pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
        tiles.append((geom, field, size, pos))
    end = max(pos[0] + size[0] for _, _, size, pos in tiles)
    for geom, field, size, pos in tiles:
        if not np.isclose(pos[0] + size[0], end):
            continue
        values = np.fromstring(field.get("elevation"), sep=" ").reshape(int(field.get("nrow")), int(field.get("ncol")))
        edge = np.repeat(values[:, -1:], 2, axis=1)
        # MuJoCo rescales each hfield independently at compilation. Rebase the
        # edge's own range to preserve its metric heights after that rescaling.
        low, span = float(edge.min()), float(np.ptp(edge))
        edge = (edge - low) / span if span > 1e-12 else np.zeros_like(edge)
        height = size[2] * span if span > 1e-12 else 0.01
        name = f"bench_runout_{field.get('name')}"
        ET.SubElement(asset, "hfield", name=name, nrow=field.get("nrow"), ncol="2",
                      size=f"500 {size[1]:.12g} {height:.12g} {size[3]:.12g}",
                      elevation=" ".join(f"{v:.12g}" for v in edge.ravel()))
        attrs = dict(geom.attrib)
        attrs.update(name=name, hfield=name, pos=f"{end + 500:.12g} {pos[1]:.12g} {pos[2] + low * size[2]:.12g}")
        ET.SubElement(body, "geom", **attrs)


def _simplify_gravel_visual(root: ET.Element) -> None:
    """Render gravel at 4 cm while retaining every 1 cm collision sample.

    The standalone full-track visual hfield has over 13 million vertices and
    can exhaust the OpenGL renderer. Textures and decorative pebble meshes stay.
    """
    field = root.find("asset/hfield[@name='env26_visual_hf']")
    data = np.fromstring(field.get("elevation"), sep=" ").reshape(int(field.get("nrow")), int(field.get("ncol")))
    visual = data[::4, ::4]
    low, span = float(visual.min()), float(np.ptp(visual))
    size = np.fromstring(field.get("size"), sep=" ")
    geom = root.find("worldbody/geom[@name='track_visual_surface']")
    pos = np.fromstring(geom.get("pos"), sep=" ")
    pos[2] += low * size[2]
    size[2] *= span
    visual = (visual - low) / span
    field.set("nrow", str(visual.shape[0]))
    field.set("ncol", str(visual.shape[1]))
    field.set("size", " ".join(f"{v:.12g}" for v in size))
    field.set("elevation", " ".join(f"{v:.12g}" for v in visual.ravel()))
    geom.set("pos", " ".join(f"{v:.12g}" for v in pos))


def _configure_view(root: ET.Element) -> None:
    # The long runout must not enlarge MuJoCo's automatic scene extent and
    # move its near clipping plane past the robot in the benchmark chase cam.
    statistic = root.find("statistic")
    if statistic is None:
        statistic = ET.SubElement(root, "statistic")
    statistic.set("center", "50 0 0")
    statistic.set("extent", "120")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    view_map = visual.find("map")
    if view_map is None:
        view_map = ET.SubElement(visual, "map")
    view_map.set("znear", "0.0001")


def build(key: str) -> str:
    """Keep source terrain assets and contacts; inherit physics from dhav1w.xml.

    Procedural texture bytes need a file for XML reload in rollout subprocesses.
    Write it atomically alongside the generated scene, never into source folders.
    """
    sys.path.insert(0, str(REPO))
    number, module, _ = WORLDS[key]
    source = import_module(f"terrain_envs.{key}.{module}")
    # The original gravel slab ends at exactly 100 m. Extend the configured track
    # so crossing the benchmark finish cannot drive the front wheels off an edge.
    cfg = source.Env26GravelCfg(track_length=112.0) if number == 26 else None
    terrain, meta = getattr(source, f"build_env{number}_spec")(cfg=cfg, seed=0, y_centered=True)
    texture = XMLS / f"scene_bench_{key}_albedo.png"
    tmp = texture.with_suffix(f".tmp{np.random.randint(1 << 30)}.png")
    Image.fromarray(np.flipud(meta["tex_rgb"])).save(tmp)
    tmp.replace(texture)
    for tex in terrain.textures:
        if tex.data:
            tex.file = str(texture.resolve())
            tex.data = b""
    root = ET.fromstring(terrain.to_xml())
    if number == 26:
        _simplify_gravel_visual(root)
    # The robot include supplies compiler defaults, timestep and integrator.
    for tag in ("compiler", "option"):
        for element in root.findall(tag):
            root.remove(element)
    root.insert(0, ET.Element("include", file="dhav1w.xml"))
    body = root.find("worldbody")
    # Source terrain starts at x=0; rear wheels spawn at negative x.
    ET.SubElement(body, "geom", name="bench_spawn_extension", type="box",
                  pos="-1 0 -0.125", size="1 7 0.125", friction="0.8 0.015 0.005",
                  contype="1", conaffinity="1", condim="6", priority="2", rgba="0.25 0.35 0.18 1")
    # Robot wheels have priority 1, which would otherwise mask the source tiles'
    # varying friction. Give physical terrain contacts priority over the wheels.
    for geom in body.findall("geom"):
        if geom.get("type") == "hfield" and geom.get("contype", "1") != "0":
            geom.set("priority", "2")
    _add_runout(root)
    _configure_view(root)
    return ET.tostring(root, encoding="unicode")


def ready(key: str) -> bool:
    return (XMLS / f"scene_bench_{key}_albedo.png").exists()
