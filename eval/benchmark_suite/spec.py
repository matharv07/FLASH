"""Submission loading, operating-envelope extraction and the TorchScript contract check.

Everything the benchmark decides about a policy (its top speed, the lateral / yaw /
pose ranges it is swept over) comes from that submission's own ``deploy.yaml`` --
the same file the organisers' evaluator reads -- so the suite is dynamic per
submission and never assumes our numbers.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
XMLS = REPO / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls"
NUM_ACTIONS = 16


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@dataclass
class Submission:
    name: str
    dir: Path
    policy: Path
    deploy: Path
    cfg: dict
    vx: tuple[float, float]
    vy: tuple[float, float]
    wz: tuple[float, float]
    pose: dict | None              # {"height": (lo, hi), "pitch": (...), "roll": (...), "nominal_height": h}
    obs_dim: int | None
    files: dict = field(default_factory=dict)   # name -> sha256

    @property
    def vx_max(self) -> float:
        return float(self.vx[1])

    @property
    def vy_max(self) -> float:
        return float(max(abs(self.vy[0]), abs(self.vy[1])))

    @property
    def wz_max(self) -> float:
        return float(max(abs(self.wz[0]), abs(self.wz[1])))

    def envelope(self) -> dict:
        return {"lin_vel_x": list(self.vx), "lin_vel_y": list(self.vy), "ang_vel_z": list(self.wz),
                "pose": self.pose, "obs_dim": self.obs_dim}


def _rng(cfg: dict, key: str, default: tuple[float, float]) -> tuple[float, float]:
    v = (cfg.get("twist_command") or {}).get(key)
    if not v or len(v) != 2:
        return default
    return float(v[0]), float(v[1])


def load_submission(path: str | Path, name: str | None = None, policy: str | None = None,
                    vx_max: float | None = None) -> Submission:
    d = Path(path).resolve()
    if d.is_file():                       # a final.pt path was given
        policy, d = str(d), d.parent
    pol = Path(policy).resolve() if policy else d / "final.pt"
    dep = d / "deploy.yaml"
    if not pol.is_file():
        raise SystemExit(f"[benchmark] no policy at {pol} (expected <submission>/final.pt)")
    if not dep.is_file():
        raise SystemExit(f"[benchmark] no deploy.yaml in {d}: it defines the command envelope, "
                         "gains and observation layout, so nothing can be evaluated without it")
    cfg = yaml.safe_load(dep.read_text()) or {}
    vx = _rng(cfg, "lin_vel_x", (-1.0, 3.0))
    if vx_max is not None:
        vx = (vx[0], float(vx_max))
    pc = cfg.get("pose_command") or None
    pose = None
    if pc:
        pose = {"nominal_height": float(pc.get("nominal_height", 0.0))}
        for k in ("height", "pitch", "roll"):
            r = pc.get(f"{k}_range")
            if r and len(r) == 2:
                pose[k] = (float(r[0]), float(r[1]))
    n1, hist = cfg.get("num_one_step_obs"), cfg.get("history_size")
    obs_dim = int(n1) * int(hist) if n1 and hist else None
    files = {p.name: sha256(p) for p in sorted(d.iterdir()) if p.is_file() and p.stat().st_size < 200e6}
    if pol.parent != d:
        files[pol.name] = sha256(pol)
    return Submission(name=name or d.name, dir=d, policy=pol, deploy=dep, cfg=cfg, vx=vx,
                      vy=_rng(cfg, "lin_vel_y", (-1.0, 1.0)), wz=_rng(cfg, "ang_vel_z", (-1.5, 1.5)),
                      pose=pose, obs_dim=obs_dim, files=files)


def contract_check(sub: Submission) -> dict:
    """Load final.pt the way the organisers do and test the deploy contract.

    Checks: TorchScript (torch.jit.load), input width == deploy.yaml num_one_step_obs x
    history_size, output (B, 16), finite, deterministic, batch-independent (no hidden
    coupling between rows), stateless across calls, and single-sample CPU latency
    against the 20 ms control period.
    """
    import torch

    checks: list[dict] = []

    def add(name, status, detail=""):
        checks.append({"check": name, "status": status, "detail": detail})

    for key in ("actions", "observations", "num_one_step_obs", "history_size", "history_layout",
                "twist_command"):
        add(f"deploy.yaml has '{key}'", "PASS" if key in sub.cfg else "FAIL")

    out = {"checks": checks, "torchscript": False, "latency_ms": None}
    try:
        ts = torch.jit.load(str(sub.policy), map_location="cpu")
        ts.eval()
        out["torchscript"] = True
        add("final.pt is TorchScript (torch.jit.load)", "PASS")
    except Exception as e:  # noqa: BLE001
        try:
            ck = torch.load(sub.policy, map_location="cpu", weights_only=False)
            kind = "raw rsl_rl checkpoint" if isinstance(ck, dict) and "actor_state_dict" in ck else type(ck).__name__
        except Exception:  # noqa: BLE001
            kind = "unreadable"
        add("final.pt is TorchScript (torch.jit.load)", "FAIL",
            f"{kind}: the organisers' contract requires TorchScript ({str(e)[:120]})")
        return out

    n = sub.obs_dim or 0
    if not n:
        add("input width from deploy.yaml", "FAIL", "num_one_step_obs / history_size missing")
        return out
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            y0 = ts(torch.zeros(1, n))
    except Exception as e:  # noqa: BLE001
        add(f"accepts (1, {n}) input", "FAIL", str(e)[:200])
        return out
    add(f"accepts (1, {n}) input", "PASS")
    add("output shape (1, 16)", "PASS" if tuple(y0.shape) == (1, NUM_ACTIONS) else "FAIL", str(tuple(y0.shape)))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, n, generator=g)
    with torch.inference_mode():
        a, b = ts(x), ts(x)
        single = ts(x[5:6])
        again = ts(torch.zeros(1, n))
    add("finite output", "PASS" if bool(torch.isfinite(a).all()) else "FAIL")
    add("deterministic (same input -> same output)", "PASS" if torch.equal(a, b) else "FAIL")
    err = float((single - a[5:6]).abs().max())
    tol = 1e-5 * max(1.0, float(a.abs().max()))      # relative to the action size: float32 matmul noise
    add("batch-independent rows", "PASS" if err < tol else "FAIL", f"max diff {err:.1e} (tolerance {tol:.1e})")
    err = float((again - y0).abs().max())
    add("stateless across calls", "PASS" if err < 1e-6 else "FAIL", f"max diff {err:.1e}")
    xs = torch.randn(1, n, generator=g)
    with torch.inference_mode():
        for _ in range(20):
            ts(xs)
        t0 = time.perf_counter()
        for _ in range(200):
            ts(xs)
    lat = (time.perf_counter() - t0) / 200 * 1e3
    out["latency_ms"] = lat
    add("CPU latency (1 thread, batch 1)", "PASS" if lat < 5.0 else ("WARN" if lat < 20.0 else "FAIL"),
        f"{lat:.2f} ms per call vs a {1e3 * float(sub.cfg.get('policy_dt', 0.02)):.0f} ms control period")
    return out
