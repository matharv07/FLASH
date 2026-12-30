"""Convert the licensed DHAV-1W URDF to a local Isaac Lab USD asset.

Run with ``<IsaacLab>/isaaclab.sh -p scripts/isaaclab/import_dhav1w.py --headless``.
The generated USD stays untracked and is governed by the source asset license.
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

repo = Path(__file__).resolve().parents[2]
urdf = repo / "xterra_loco/mjlab/assets/dhav1w/urdf/dhav1w_rl.urdf"
output = repo / "xterra_loco/isaaclab/assets/generated"
output.mkdir(parents=True, exist_ok=True)
try:
    cfg = UrdfConverterCfg(
        asset_path=str(urdf),
        usd_dir=str(output),
        usd_file_name="dhav1w.usd",
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        force_usd_conversion=True,
    )
    converter = UrdfConverter(cfg)
    print(f"Converted {urdf} -> {converter.usd_path}", flush=True)
except Exception:
    # Isaac Sim's app.close() may exit before buffered exception output is shown.
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
