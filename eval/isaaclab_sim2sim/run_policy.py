"""Run an exported Plan A policy (trained in MuJoCo) on the DHAV-1W Isaac Lab terrains.

    isaaclab.sh -p scripts/isaaclab/run_policy.py --headless --enable_cameras            # one clip per terrain
    ... --terrains blocks --vx 6.5 --seconds 20                                          # one longer, faster run
    ... --check --headless --terrains flat blocks --motor main_linear                    # numbers only, no video

Import the robot USD first (scripts/isaaclab/import_dhav1w.py). See docs/ISAACLAB_ENVIRONMENT.md.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

p = argparse.ArgumentParser()
p.add_argument("--check", action="store_true")
p.add_argument("--motor", choices=("trained", "main_linear", "main_v2"), default="trained")
p.add_argument("--vx", type=float, default=2.0, help="forward command, m/s")
p.add_argument("--seconds", type=float, default=10.0)
p.add_argument("--difficulty", type=float, default=0.5)
p.add_argument("--terrains", nargs="*", default=None)
p.add_argument("--out", default=str(REPO / "videos/isaac_policy"), help="output folder (git-ignored by default)")
p.add_argument("--policy_dir", default=str(HERE / "policies/p2dmid_m1800"),
               help="folder with final.pt, deploy.yaml and motor.json (torque limits per joint, deploy.yaml order)")
p.add_argument("--label", default="P2DMid_m1800 (trained in MuJoCo)")
p.add_argument("--rows", type=int, default=7, help="tiles along the driving direction")
p.add_argument("--png_step", type=int, default=1000)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

try:
    import numpy as np
    import torch
    import yaml
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.sensors.camera import Camera, CameraCfg
    from PIL import Image, ImageDraw, ImageFont

    sys.path.insert(0, str(REPO))
    from xterra_loco.isaaclab.scene import make_scene_cfg
    from xterra_loco.isaaclab.terrains.config import make_terrain_cfg

    policy_dir = Path(args.policy_dir)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    deploy = yaml.safe_load(open(policy_dir / "deploy.yaml"))
    motor = json.load(open(policy_dir / "motor.json"))
    policy = torch.jit.load(str(policy_dir / "final.pt"), map_location="cpu").eval()
    NAMES = deploy["joint_names"]
    assert NAMES == deploy["action_joint_order"]
    DT, DECIM = deploy["sim_dt"], deploy["decimation"]
    FRAMES = deploy["history_size"]
    assert deploy["history_layout"] == "term_major_oldest_first"

    from PIL import Image

    def make_texture(path, a, b, line):
        """2 m x 2 m tile: 1 m checker, grain, 25 cm fine grid and 1 m seams."""
        n = 1024
        yy, xx = np.mgrid[0:n, 0:n]
        check = ((xx // (n // 2)) + (yy // (n // 2))) % 2
        img = np.where(check[..., None] == 0, np.array(a, float), np.array(b, float))
        rng = np.random.default_rng(0)
        coarse = np.asarray(Image.fromarray((rng.random((128, 128)) * 255).astype(np.uint8)).resize((n, n)), float)
        img += ((coarse - 127.0) * 0.14 + rng.normal(0.0, 7.0, (n, n)))[..., None]
        img[(xx % (n // 8) < 2) | (yy % (n // 8) < 2)] *= 0.82
        img[(xx % (n // 2) < 6) | (yy % (n // 2) < 6)] = line
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)

    def texture_ground():
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
        stage = omni.usd.get_context().get_stage()
        make_texture(out / "tex_ground.png", (92, 104, 96), (132, 142, 130), (215, 215, 205))
        make_texture(out / "tex_block.png", (196, 108, 40), (222, 138, 58), (60, 40, 25))

        def material(name, png):
            mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
            sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
            sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
            sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
            sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
            for key, kind, value in (
                    ("diffuse_texture", Sdf.ValueTypeNames.Asset, Sdf.AssetPath(str(png))),
                    ("project_uvw", Sdf.ValueTypeNames.Bool, True),
                    ("world_or_object", Sdf.ValueTypeNames.Bool, True),
                    ("texture_scale", Sdf.ValueTypeNames.Float2, Gf.Vec2f(0.5, 0.5)),
                    ("reflection_roughness_constant", Sdf.ValueTypeNames.Float, 0.85)):
                sh.CreateInput(key, kind).Set(value)
            out_ = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
            for create in (mat.CreateSurfaceOutput, mat.CreateDisplacementOutput, mat.CreateVolumeOutput):
                create("mdl").ConnectToSource(out_)
            return mat

        ground, block = material("Ground", out / "tex_ground.png"), material("Block", out / "tex_block.png")
        meshes = [pr for pr in stage.Traverse()
                  if pr.IsA(UsdGeom.Mesh) and str(pr.GetPath()).startswith("/World/ground")]
        assert meshes, "no terrain mesh found"
        for k, prim in enumerate(meshes):
            # The collision mesh stays untouched (and hidden); what is drawn are two visual-only copies of its faces.
            mesh = UsdGeom.Mesh(prim)
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            pts = np.array([list(xf.Transform(Gf.Vec3d(*map(float, v)))) for v in mesh.GetPointsAttr().Get()])
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            raised = pts[:, 2][faces].max(axis=1) > 0.002
            for name, mask, mat in (("ground", ~raised, ground), ("blocks", raised, block)):
                if not mask.any():
                    continue
                used, local = np.unique(faces[mask], return_inverse=True)
                vis = UsdGeom.Mesh.Define(stage, f"/World/TerrainVisual/{name}_{k}")
                vis.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts[used].astype(np.float32)))
                vis.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(local.reshape(-1).astype(np.int32)))
                vis.CreateFaceVertexCountsAttr(Vt.IntArray([3] * int(mask.sum())))
                vis.CreateSubdivisionSchemeAttr("none")
                UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(mat)
            UsdGeom.Imageable(prim).MakeInvisible()
            print(f"textured {prim.GetPath()}: {int(raised.sum())} block faces of {len(raised)}", flush=True)

    # ---- terrain atlas: 3 rows (driving direction) x one column per distinct tile type ----
    tiles = {}
    for stage in ("plan_a", "p2c", "v4"):
        for name, cfg in make_terrain_cfg(stage).sub_terrains.items():
            tiles.setdefault(name, (stage, cfg))
    wanted = args.terrains or (["flat"] if args.check else list(tiles))
    sub = {}
    for name in wanted:
        sub[name] = tiles[name][1]
        sub[name].proportion = 1.0 / len(wanted)

    scene_cfg = make_scene_cfg("plan_a", 1)
    gen = scene_cfg.terrain.terrain_generator
    gen.sub_terrains = sub
    gen.num_rows, gen.num_cols = args.rows, len(wanted)
    gen.difficulty_range = (args.difficulty, args.difficulty)
    gen.border_width = 5.0
    scene_cfg.terrain.physics_material = sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8,
                                                                        restitution=0.0)
    scene_cfg.terrain.visual_material = None
    scene_cfg.light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=420.0))
    scene_cfg.sun = AssetBaseCfg(
        prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=1500.0, angle=0.5),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.884, 0.354, 0.306, 0.0)))

    # Torques are computed here (training's torque-speed curve), so the PhysX drives are switched off.
    def drive(expr, armature):
        return ImplicitActuatorCfg(joint_names_expr=expr, stiffness=0.0, damping=0.0, armature=armature,
                                   effort_limit_sim=200.0, velocity_limit_sim=100.0, friction=0.0,
                                   viscous_friction=0.0)

    scene_cfg.robot = scene_cfg.robot.replace(actuators={
        "legs": drive([".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"], 0.013841),
        "wheels": drive([".*_wheel_joint"], 0.01),
    })

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device))
    scene = InteractiveScene(scene_cfg)
    cam = None
    if not args.check:
        cam = Camera(CameraCfg(
            prim_path="/World/PreviewCamera", update_period=0, height=720, width=1280, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=22.0, focus_distance=5.0, horizontal_aperture=20.955,
                                             clipping_range=(0.1, 200.0))))
    if not args.check:
        texture_ground()
    sim.reset()
    robot = scene["robot"]
    dev = sim.device

    ids, found = robot.find_joints(NAMES, preserve_order=True)
    assert list(found) == NAMES, found
    print("PhysX joint order:", robot.joint_names, flush=True)
    print(f"robot mass {float(robot.root_physx_view.get_masses().sum()):.2f} kg", flush=True)

    mat = robot.root_physx_view.get_material_properties()
    mat[..., 0] = 0.8
    mat[..., 1] = 0.8
    mat[..., 2] = 0.0
    robot.root_physx_view.set_material_properties(mat, torch.arange(1))

    t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
    default = t(deploy["default_joint_pos"])
    kp, kd = t(deploy["stiffness"]), t(deploy["damping"])
    effort, sat, vnl = t(motor["effort"]), t(motor["sat"]), t(motor["v_nl"])
    v_corner = vnl * (1.0 + effort / sat)
    is_wheel = torch.tensor(["wheel" in n for n in NAMES], device=dev)
    wheel_d = 0.045
    kinds = ["wheel" if "wheel" in n else "calf" if "calf" in n else "leg" for n in NAMES]
    if args.motor != "trained":
        table = {"main_linear": {"leg": (40.0, 40.0, 19.0315), "calf": (80.0, 80.0, 9.51575), "wheel": (14.0, 14.0, 45.0)},
                 "main_v2": {"leg": (34.3, 82.65, 20.0), "calf": (68.6, 165.3, 10.0), "wheel": (14.0, 33.73, 45.0)}}[args.motor]
        effort, sat, vnl = (t([table[k][i] for k in kinds]) for i in range(3))
        wheel_d = {"main_linear": 0.03388889, "main_v2": 0.0887}[args.motor]
    passive_d = torch.where(is_wheel, t(wheel_d), t(0.1))
    v_corner = vnl * (1.0 + effort / sat)   # must follow the motor law chosen above
    peak_tau = torch.zeros(16, device=dev)
    peak_dq = torch.zeros(16, device=dev)
    print("MOTOR", args.motor, {k: [round(float(v[kinds.index(k)]), 3) for v in (effort, sat, vnl)] for k in ("leg", "calf", "wheel")},
          "wheel_damping", wheel_d, flush=True)
    d = robot.data
    pv = robot.root_physx_view
    dump = {"joint_names": robot.joint_names, "body_names": robot.body_names,
            "mass": pv.get_masses()[0].tolist(), "inertia": pv.get_inertias()[0].tolist(), "com": pv.get_coms()[0].tolist()}
    for key in ("joint_pos_limits", "joint_vel_limits", "joint_effort_limits", "joint_armature",
                "joint_friction_coeff", "joint_viscous_friction_coeff", "joint_stiffness", "joint_damping"):
        if hasattr(d, key):
            dump[key] = getattr(d, key)[0].tolist()
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    cols = []
    for pr in Usd.PrimRange(omni.usd.get_context().get_stage().GetPrimAtPath("/World/envs/env_0/Robot"),
                            Usd.TraverseInstanceProxies()):
        if pr.HasAPI(UsdPhysics.CollisionAPI) or pr.HasAPI(UsdPhysics.MeshCollisionAPI):
            approx = UsdPhysics.MeshCollisionAPI(pr).GetApproximationAttr().Get() if pr.HasAPI(UsdPhysics.MeshCollisionAPI) else None
            size = {a: str(pr.GetAttribute(a).Get()) for a in ("radius", "height", "axis", "size") if pr.GetAttribute(a).IsValid() and pr.GetAttribute(a).Get() is not None}
            cols.append([str(pr.GetPath()).split("Robot/")[1], str(pr.GetTypeName()), str(approx), size])
    dump["collisions"] = cols
    json.dump(dump, open(out / "physx_dump.json", "w"))
    FRICTIONLOSS = 0.2
    scale = torch.zeros(16, device=dev)
    lo = torch.full((16,), -math.inf, device=dev)
    hi = torch.full((16,), math.inf, device=dev)
    for term in deploy["actions"].values():
        for name, s in zip(term["joint_names"], term["scale"]):
            i = NAMES.index(name)
            scale[i] = s
            if name in (term.get("clip") or {}):
                lo[i], hi[i] = term["clip"][name]
    offset = torch.where(is_wheel, t(0.0), default)

    def frame(cmd, last_action):
        q = robot.data.joint_pos[0, ids]
        dq = robot.data.joint_vel[0, ids]
        q_rel = torch.where(is_wheel, t(0.0), q - default)
        parts = [t(cmd), robot.data.root_ang_vel_b[0] * 0.25, robot.data.projected_gravity_b[0], q_rel,
                 dq * 0.05, last_action, t([0.0, 0.0, 0.0])]
        return [x.clamp(-100, 100).cpu() for x in parts]

    def substep(target, render):
        q = robot.data.joint_pos[0, ids]
        dq = robot.data.joint_vel[0, ids]
        tau = torch.where(is_wheel, kd * (target - dq), kp * (target - q) - kd * dq)
        v = torch.maximum(torch.minimum(dq, v_corner), -v_corner)
        t_hi = torch.minimum(sat * (1.0 - v / vnl), effort)
        t_lo = torch.maximum(sat * (-1.0 - v / vnl), -effort)
        tau = torch.maximum(torch.minimum(tau, t_hi), t_lo)
        tau = tau - passive_d * dq - FRICTIONLOSS * torch.tanh(dq / 0.5)
        peak_tau.copy_(torch.maximum(peak_tau, (tau + passive_d * dq + FRICTIONLOSS * torch.tanh(dq / 0.5)).abs()))
        peak_dq.copy_(torch.maximum(peak_dq, dq.abs()))
        robot.set_joint_effort_target(tau.unsqueeze(0), joint_ids=ids)
        scene.write_data_to_sim()
        sim.step(render=render)
        scene.update(DT)

    def reset(origin):
        root = robot.data.default_root_state.clone()
        root[0, :3] = origin + t([0.0, 0.0, deploy["init_pos_z"]])
        root[0, 3:7] = t([1.0, 0.0, 0.0, 0.0])
        root[0, 7:] = 0.0
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        jp = robot.data.default_joint_pos.clone()
        jp[0, ids] = default
        robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
        scene.reset()
        scene.update(DT)

    def follow():
        base = robot.data.root_pos_w[0]
        cam.set_world_poses_from_view((base + t([-2.3, -2.7, 1.35])).unsqueeze(0),
                                      (base + t([0.25, 0.0, -0.12])).unsqueeze(0))

    font = None if args.check else ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    results = []
    n_policy = int(round(args.seconds / (DT * DECIM)))

    for col, name in enumerate(wanted):
        origin = scene.terrain.terrain_origins[0, col].clone()
        reset(origin)
        peak_tau.zero_()
        peak_dq.zero_()
        start = robot.data.root_pos_w[0].clone()
        last_action = torch.zeros(16, device=dev)
        history = None
        ff = None
        if cam is not None:
            ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
                 "1280x720", "-framerate", "25", "-i", "-", "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt",
                 "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
            follow()
            for _ in range(40):   # renderer warm-up, physics paused
                sim.render()
        fell_at, speeds, step = None, [], 0
        for k in range(n_policy):
            quat = robot.data.root_quat_w[0]
            yaw = math.atan2(float(2 * (quat[0] * quat[3] + quat[1] * quat[2])),
                             float(1 - 2 * (quat[2] ** 2 + quat[3] ** 2)))
            drift = float(robot.data.root_pos_w[0, 1] - start[1])
            wz = max(-0.5, min(0.5, -1.0 * yaw - 0.25 * drift))   # heading / lane hold, like a pilot
            cmd = [args.vx, 0.0, wz]
            now = frame(cmd, last_action)
            if history is None:
                history = [x.repeat(FRAMES, 1) for x in now]
            else:
                history = [torch.cat((h[1:], x.unsqueeze(0))) for h, x in zip(history, now)]
            obs = torch.cat([h.flatten() for h in history]).unsqueeze(0).float()
            assert obs.shape[1] == 1200
            with torch.no_grad():
                action = policy(obs)[0].to(dev).clamp(-100, 100)
            last_action = action
            target = torch.maximum(torch.minimum(offset + scale * action, hi), lo)
            for s in range(DECIM):
                step += 1
                capture = cam is not None and step % 8 == 0   # 25 frames per second
                if capture:
                    follow()
                substep(target, capture)
                if capture:
                    cam.update(8 * DT)
                    rgb = cam.data.output["rgb"][0, :, :, :3].cpu().numpy().astype(np.uint8)
                    im = Image.fromarray(rgb)
                    d = ImageDraw.Draw(im)
                    d.rectangle((12, 12, 800, 82), fill=(10, 22, 33))
                    vxy = float(robot.data.root_lin_vel_b[0, 0])
                    d.text((22, 18), f"Isaac Sim | {args.label} | {name}", font=font, fill="white")
                    state = "" if fell_at is None else f" | FELL at {fell_at:.1f}s"
                    d.text((22, 48), f"t {step * DT:4.1f}s  cmd {args.vx:.1f} m/s  speed {vxy:4.1f} m/s  dist {float(robot.data.root_pos_w[0, 0] - start[0]):5.1f} m{state}",
                           font=font, fill="white")
                    ff.stdin.write(np.asarray(im).tobytes())
                    if step == args.png_step:
                        im.save(out / f"{name}.png")
            sec = (k + 1) * DT * DECIM
            up = -float(robot.data.projected_gravity_b[0, 2])
            if fell_at is None and up < 0.5:
                fell_at = sec
            speeds.append(float(robot.data.root_lin_vel_b[0, 0]))
            if not args.check and (k + 1) % 50 == 0:
                print(f"SEC {sec:4.1f} vx={speeds[-1]:+.2f}", flush=True)
            if args.check and (k + 1) % 50 == 0:
                g = robot.data.projected_gravity_b[0].tolist()
                print(f"t={sec:4.1f} z={float(robot.data.root_pos_w[0, 2] - origin[2]):.3f} vx={speeds[-1]:+.2f} "
                      f"x={float(robot.data.root_pos_w[0, 0] - start[0]):+.2f} y={drift:+.2f} "
                      f"grav=({g[0]:+.2f},{g[1]:+.2f},{g[2]:+.2f})", flush=True)
        if ff is not None:
            ff.stdin.close()
            if ff.wait(timeout=60):
                raise RuntimeError("ffmpeg failed for " + name)
        res = {"terrain": name, "recipe": tiles[name][0], "fell_at_s": fell_at,
               "distance_x_m": round(float(robot.data.root_pos_w[0, 0] - start[0]), 2),
               "lateral_drift_m": round(float(robot.data.root_pos_w[0, 1] - start[1]), 2),
               "mean_forward_speed_after_2s": round(float(np.mean(speeds[100:])), 2),
               "end_height_m": round(float(robot.data.root_pos_w[0, 2] - origin[2]), 3),
               "peak_forward_speed": round(float(np.max(speeds)), 2),
               "mean_forward_speed_after_4s": round(float(np.mean(speeds[200:])), 2) if len(speeds) > 200 else None}
        for k in ("leg", "calf", "wheel"):
            m_ = torch.tensor([x == k for x in kinds], device=dev)
            res[f"{k}_peak_speed_rad_s"] = round(float(peak_dq[m_].max()), 1)
            res[f"{k}_peak_torque_Nm"] = round(float(peak_tau[m_].max()), 1)
        res["motor"] = args.motor
        results.append(res)
        json.dump({"vx_cmd": args.vx, "difficulty": args.difficulty, "seconds": args.seconds, "results": results},
                  open(out / f"results_{args.motor}.json" if args.check else out / "results.json", "w"), indent=1)
        print("RESULT", json.dumps(res), flush=True)
    print("ALL_DONE", flush=True)
except BaseException:
    traceback.print_exc()
    os._exit(1)
os._exit(0)   # Kit shutdown hangs on this host
