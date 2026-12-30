"""2nd-order Butterworth low-pass on the policy's ACTIONS, after the actor (EXPERIMENT_PLAN.md, E3).

    actor (Plan A, unchanged)  ->  mu_t (raw 16-D)  ->  y_t = b0 mu_t - a1 y_{t-1} - a2 y_{t-2}  ->  motors

The filter sits inside the training loop (the policy learns with its delay) and inside the exported ``final.pt``.

Why the all-pole form. A textbook (bilinear) Butterworth needs the last two RAW network outputs as well as the last
two filtered ones. The observation history only holds the action the robot actually executed, i.e. the FILTERED
``y_{t-1}``, ``y_{t-2}`` (newest two frames of the ``last_action`` term). Placing the two 2nd-order Butterworth poles
(``s = w_c e^{+-j 3 pi / 4}``) with the matched-z transform ``z = e^{s dt}`` and no zeros needs only those, so the
deployed policy stays a pure function of the 1200-D history and the evaluator is unchanged. ``b0 = 1 + a1 + a2``
gives unit gain at 0 Hz (a constant command passes unchanged).

``cutoff_hz = 0`` is the identity (b0 = 1, a1 = a2 = 0): the module then changes nothing, so the actor's state dict
and every old checkpoint are untouched (the filter has no parameters or buffers).
"""

from __future__ import annotations

import cmath
import math

import torch
import torch.nn as nn

LAST_ACTION_TERM = 5  # index of ``last_action`` in DHAV1W_TERM_DIMS = (cmd, gyro, gravity, q, dq, last_action, pose)


def butterworth_coeffs(cutoff_hz: float, dt: float) -> tuple[float, float, float]:
    """(b0, a1, a2) of ``y_t = b0 x_t - a1 y_{t-1} - a2 y_{t-2}``; identity for ``cutoff_hz <= 0``."""
    if cutoff_hz <= 0.0:
        return 1.0, 0.0, 0.0
    if cutoff_hz >= 0.5 / dt:
        raise ValueError(f"cutoff {cutoff_hz} Hz must be below Nyquist {0.5 / dt} Hz")
    wc = 2.0 * math.pi * cutoff_hz
    z = cmath.exp(wc * complex(-1.0, 1.0) / math.sqrt(2.0) * dt)   # one of the conjugate pole pair
    a1, a2 = -2.0 * z.real, abs(z) ** 2
    return 1.0 + a1 + a2, a1, a2


def gain(cutoff_hz: float, dt: float, freq_hz: float) -> float:
    """|H(e^{j w dt})| of the filter at ``freq_hz`` (for docs and tests)."""
    b0, a1, a2 = butterworth_coeffs(cutoff_hz, dt)
    z1 = cmath.exp(-1j * 2.0 * math.pi * freq_hz * dt)
    return abs(b0 / (1.0 + a1 * z1 + a2 * z1 * z1))


class ButterworthActionFilter(nn.Module):
    """``(mu [B, A], raw history [B, H*F]) -> filtered action [B, A]``; TorchScript-able, no parameters."""

    def __init__(self, cutoff_hz: float, dt: float, term_dims: tuple[int, ...], history: int,
                 action_term: int = LAST_ACTION_TERM) -> None:
        super().__init__()
        self.b0, self.a1, self.a2 = butterworth_coeffs(cutoff_hz, dt)
        self.cutoff_hz = float(cutoff_hz)
        width = int(term_dims[action_term])
        start = history * int(sum(term_dims[:action_term]))   # term-major: each term holds its H frames
        self.width = width
        self.i1 = start + (history - 1) * width               # newest frame = y_{t-1}
        self.i2 = start + (history - 2) * width               # y_{t-2}
        # Soft action bound (off until set_soft_bounds): non-persistent buffers, so state dicts are unchanged.
        self.bounded = False
        self.register_buffer("lo", torch.full((width,), -1e9), persistent=False)
        self.register_buffer("hi", torch.full((width,), 1e9), persistent=False)
        self.register_buffer("m", torch.ones(width), persistent=False)

    def set_soft_bounds(self, lo: list[float], hi: list[float], margin_frac: float) -> None:
        """Smoothly saturate the output into [lo, hi] (RAW action units, action_joint_order).

        Identity in the interior; within ``margin_frac`` of the range from either bound the output follows
        ``edge + m * tanh((x - edge) / m)`` (C1-continuous, never reaches the bound). Unbounded joints: +-inf.
        The robot's hard per-joint clip (deploy.yaml) then never binds on the deterministic action, so the policy
        never sits in a gradient-free region and never commands past the joint range (the PD-error exploit).
        """
        lo_t = torch.tensor(lo, dtype=torch.float32).clamp(min=-1e9)
        hi_t = torch.tensor(hi, dtype=torch.float32).clamp(max=1e9)
        fin = torch.isfinite(torch.tensor(lo)) & torch.isfinite(torch.tensor(hi))
        m = torch.where(fin, (hi_t - lo_t) * float(margin_frac), torch.ones_like(lo_t)).clamp(min=1e-6)
        self.lo.copy_(lo_t.to(self.lo.device)); self.hi.copy_(hi_t.to(self.hi.device)); self.m.copy_(m.to(self.m.device))
        self.bounded = bool(margin_frac > 0.0)

    def soft_bound(self, y: torch.Tensor) -> torch.Tensor:
        a, b = self.hi - self.m, self.lo + self.m
        up = a + self.m * torch.tanh((y - a) / self.m)
        dn = b + self.m * torch.tanh((y - b) / self.m)
        return torch.where(y > a, up, torch.where(y < b, dn, y))

    @torch.jit.unused
    def filtered(self, mu: torch.Tensor, obs_raw: torch.Tensor) -> torch.Tensor:
        """The filtered output BEFORE the soft bound (v8: PlanAPPO's bounds loss; training only)."""
        return (self.b0 * mu - self.a1 * obs_raw[:, self.i1:self.i1 + self.width]
                - self.a2 * obs_raw[:, self.i2:self.i2 + self.width])

    def forward(self, mu: torch.Tensor, obs_raw: torch.Tensor) -> torch.Tensor:
        y1 = obs_raw[:, self.i1:self.i1 + self.width]
        y2 = obs_raw[:, self.i2:self.i2 + self.width]
        y = self.b0 * mu - self.a1 * y1 - self.a2 * y2
        if self.bounded:
            y = self.soft_bound(y)
        return y


def soft_bounds_from_deploy(deploy: dict) -> tuple[list[float], list[float]]:
    """Raw-action (lo, hi) per joint in action_joint_order from deploy.yaml: target = default * use_offset +
    scale * raw, clipped per joint, so raw bound = (clip - offset) / scale; joints without a clip get +-inf."""
    order = list(deploy["action_joint_order"])
    names = list(deploy["joint_names"])
    dflt = dict(zip(names, deploy["default_joint_pos"]))
    lo = {j: -math.inf for j in order}; hi = {j: math.inf for j in order}
    for grp in deploy["actions"].values():
        for j, sc in zip(grp["joint_names"], grp["scale"]):
            if j not in (grp.get("clip") or {}):
                continue
            c0, c1 = grp["clip"][j]
            off = float(dflt.get(j, 0.0)) if (grp.get("use_default_offset", False) and grp["kind"] == "position") else 0.0
            r0, r1 = (float(c0) - off) / float(sc), (float(c1) - off) / float(sc)
            lo[j], hi[j] = min(r0, r1), max(r0, r1)
    return [lo[j] for j in order], [hi[j] for j in order]


def apply_cmd_window(x: torch.Tensor, v_est: torch.Tensor, delta: float, n_cols: int, v_free: float = 0.0,
                     v_brake: float = 0.0, v_rev: float = 0.0) -> torch.Tensor:
    """Adaptive command scheduling inside the policy: the forward command (every history frame; the command is the
    first term of the term-major observation, 3 values per frame) may ask for at most ``delta`` m/s MORE SPEED than the
    network's own estimate. Speeding up only: with v >= 0 the command is capped at v + delta (reverse mirrored), so a
    smaller or opposite command (braking, stopping) passes unchanged. ``x`` raw observations [B, D], ``v_est`` [B, 1].
    ``v_free`` (2026-11-29, user): the window never closes below |v_free|, so every command up to v_free m/s passes untouched
    (a standing start to 2 m/s is not slowed) and a high command ramps from v_free instead of delta; continuous in the command.
    ``v_brake`` (v14, 0 = off): the braking mirror. While moving forward the command may sit at most ``v_brake`` m/s BELOW
    the estimate (reverse mirrored), so a stop / reversal from speed reaches the network as a ramp that follows the
    robot's own deceleration instead of a step. It never acts below |v_est| < v_brake (a stop from walking passes untouched)."""
    hi = (torch.relu(v_est) + delta).clamp(min=v_free)
    lo = -((torch.relu(-v_est) + delta).clamp(min=v_free))
    if v_brake > 0.0:
        lo = torch.where(v_est > 0, torch.maximum(lo, v_est - v_brake), lo)
        hi = torch.where(v_est < 0, torch.minimum(hi, v_est + v_brake), hi)
    if v_rev > 0.0:
        # v18 reverse guard (0 = off): no reversal while moving. Forward at v_est the command may not go below
        # min(v_est - v_rev, 0), so 6.5 -> -2 reaches the network as a plain stop until the robot is slower than v_rev;
        # commands >= 0 are never changed (a downhill stop / slide is not held at a positive command). Forward only, NOT
        # mirrored: a mirror would cap the forward command while the robot rolls back (dash start with a slightly negative
        # estimate, sliding back on a ramp) and slow exactly the recoveries we need.
        lo = torch.where(v_est > 0, torch.maximum(lo, torch.clamp(v_est - v_rev, max=0.0)), lo)
    out = x.clone()
    out[:, 0:n_cols:3] = torch.maximum(torch.minimum(x[:, 0:n_cols:3], hi), lo)
    return out


class CommandWindow(nn.Module):
    """Deploy wrapper: ``x -> inner(window(x, v_est(x), delta))``. ``v_est`` is the policy's own estimator + the speed
    row of the supervision decoder (target = base v_x / 3). Stateless; ``inner`` normalises and filters as before (the
    action filter reads only the last-action entries, which the window does not touch)."""

    def __init__(self, inner: nn.Module, norm: nn.Module, estimator: nn.Module, decoder: nn.Module, delta: float,
                 history: int, v_free: float = 0.0, v_brake: float = 0.0, v_rev: float = 0.0) -> None:
        super().__init__()
        self.inner, self.norm, self.estimator, self.decoder = inner, norm, estimator, decoder
        self.delta = float(delta)
        self.v_free = float(v_free)
        self.v_brake = float(v_brake)
        self.v_rev = float(v_rev)
        self.n_cols = 3 * int(history)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.decoder(self.estimator(self.norm(x)))[:, 0:1] * 3.0
        return self.inner(apply_cmd_window(x, v, self.delta, self.n_cols, self.v_free, self.v_brake,
                                           self.v_rev))


class CommandRemap(nn.Module):
    """Deploy wrapper (v16, opt-in XT_CMD_REMAP="v0,c1,v_top[,cap]"): the forward command the network sees is lifted at
    the top end so the achieved speed tracks the user's command more closely. Identity for c <= v0; linear from (v0, v0)
    to (c1, v_top); c + (v_top - c1) above c1; never above ``cap`` (the training command cap, default 6.5). Reverse and
    lateral / yaw commands are untouched. Measured basis (local top_speed dashes): every v16 policy undershoots above
    ~5 m/s (cmd 6.0 -> cruise 5.64) and cmd 6.5 is inside the training range (cap 6.5)."""

    def __init__(self, inner: nn.Module, history: int, v0: float, c1: float, v_top: float, cap: float = 6.5) -> None:
        super().__init__()
        self.inner = inner
        self.n_cols = 3 * int(history)
        self.v0, self.c1, self.v_top, self.cap = float(v0), float(c1), float(v_top), float(cap)
        self.slope = (self.v_top - self.v0) / (self.c1 - self.v0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x[:, 0:self.n_cols:3]
        mid = self.v0 + (c - self.v0) * self.slope
        top = c + (self.v_top - self.c1)
        g = torch.where(c <= self.v0, c, torch.where(c <= self.c1, mid, top))
        g = torch.where(c > self.v0, g.clamp(max=self.cap), g)
        out = x.clone()
        out[:, 0:self.n_cols:3] = g
        return self.inner(out)


class CommandRemapTable(nn.Module):
    """Deploy wrapper (v18, opt-in XT_CMD_REMAP_TABLE="u0:c0,u1:c1,..."): monotone piecewise-linear lift of the FORWARD
    command so the achieved steady speed tracks the user's command. Knots (u_i user command -> c_i command the network
    sees) must be strictly increasing in both; identity for u <= u0 and for u >= u_last (needs c0 = u0 and c_last =
    u_last, so the map is continuous and never lowers a command above the table, e.g. the command suite's 7 and 8 m/s).
    Reverse, lateral and yaw commands are untouched. Applied to every history frame, outermost (the command window and
    the reverse guard then act on the lifted command). Fitted from scripts/v18/vx_sweep.py (organisers' law)."""

    def __init__(self, inner: nn.Module, history: int, u: list[float], c: list[float]) -> None:
        super().__init__()
        if len(u) < 2 or len(u) != len(c):
            raise ValueError("remap table needs >= 2 knots")
        for i in range(1, len(u)):
            if not (u[i] > u[i - 1] and c[i] > c[i - 1]):
                raise ValueError(f"remap table not strictly increasing at knot {i}: {u[i-1]}:{c[i-1]} -> {u[i]}:{c[i]}")
        if abs(u[0] - c[0]) > 1e-9 or abs(u[-1] - c[-1]) > 1e-9:
            raise ValueError("remap table must start and end on the identity (c0 = u0, c_last = u_last)")
        self.inner = inner
        self.n_cols = 3 * int(history)
        self.register_buffer("u", torch.tensor(u, dtype=torch.float32))
        self.register_buffer("c", torch.tensor(c, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cmd = x[:, 0:self.n_cols:3]
        g = cmd
        n = self.u.shape[0]
        for i in range(n - 1):
            u0, u1, c0, c1 = self.u[i], self.u[i + 1], self.c[i], self.c[i + 1]
            seg = c0 + (cmd - u0) * (c1 - c0) / (u1 - u0)
            g = torch.where((cmd > u0) & (cmd <= u1), seg, g)
        out = x.clone()
        out[:, 0:self.n_cols:3] = g
        return self.inner(out)


def _maybe_remap(deploy: nn.Module, history: int) -> nn.Module:
    import os

    t = os.environ.get("XT_CMD_REMAP_TABLE", "").strip()
    if t:
        kn = [tuple(float(v) for v in k.split(":")) for k in t.split(",")]
        u, c = [k[0] for k in kn], [k[1] for k in kn]
        print("[INFO] command remap table inside the policy (forward only, identity outside): "
              + ", ".join(f"{a:g}->{b:g}" for a, b in kn))
        deploy = CommandRemapTable(deploy, history, u, c).eval()
    s = os.environ.get("XT_CMD_REMAP", "").strip()
    if not s:
        return deploy
    p = [float(t) for t in s.split(",")]
    v0, c1, vt = p[0], p[1], p[2]
    cap = p[3] if len(p) > 3 else 6.5
    print(f"[INFO] command remap inside the policy: forward cmd identity <= {v0:g}, {c1:g} -> {vt:g}, cap {cap:g} m/s")
    return CommandRemap(deploy, history, v0, c1, vt, cap).eval()


def command_window_from_checkpoint(deploy: nn.Module, sd: dict, acfg: dict, norm: nn.Module, net: nn.Module,
                                   history: int) -> nn.Module:
    """Wrap a loaded deploy module in CommandWindow when the run's agent.yaml has ``cmd_window`` > 0, or when
    XT_CMD_WINDOW_OVERRIDE is set (testing a checkpoint trained without it). Used by sim2sim, the suite and the export.
    XT_CMD_REMAP (opt-in) adds CommandRemap outermost, so the window sees the remapped command."""
    return _maybe_remap(_command_window(deploy, sd, acfg, norm, net, history), history)



_SHAPER_DEF = {"vx_lo": -2.0, "vx_hi": 6.5, "vy_max": 1.0, "wz_max": 1.5,          # 1 training command ranges
               "v_rough": 4.0, "dec": 0.6, "pitch": 8.5, "roll": 7.0, "g_off": -1.0,  # 2 rough-ground governor (0 = off)
               "y0": 4.5, "y1": 5.5, "kff": 0.3, "kp": 1.0, "pmax": 0.15, "gz_n": 5.0, "gz_scale": 0.25,   # 3 yaw at speed
               "kv": 0.0, "vmax_add": 0.4, "kvwz": 0.05,                                           # 4 (straight only)
               "ypitch": 8.5, "yroll": 7.0, "ywz": 0.0,    # 3 also off unless |wz cmd| >= ywz (no yaw damping on straights)
               "a_lat": 0.0, "turn_wz": 0.5,          # 5 turn governor: |wz| > turn_wz -> vx <= max(a_lat / |wz|, 1.0) (0 = off)
               "k0": 0.0, "k0max": 0.25,
               "kvr": 0.0, "vmax_add_r": 0.6, "top_lo": 0.0, "top_hi": 0.0}  # 8 top remap: [top_lo, top_hi] -> [top_lo, vx_hi] (0 = off)         # 7 reverse speed P: cmd < -0.5, v_est < 0.5, |wz| < kvwz (0 = off)              # 6 in-place drift: |vx cmd| < 0.2 and moving -> vx + clip(-k0 v_est, +-k0max)                                                       # 3 smooth-ground gate                                                         # 4 forward-speed P


class CommandShaper(nn.Module):
    """Deploy wrapper (2026-12-04, opt-in XT_SHAPER="key=val,..."; keys / defaults in _SHAPER_DEF). STATELESS: every input
    is in the 20-frame observation history (term-major, oldest first) or the policy's own speed estimate, so the contract's
    "no hidden memory" holds. Outermost of the command window; edits every history frame of the command term like
    CommandRemap. Pieces:
      1 clamp commands to the training ranges (the command suite asks 7 / 8 m/s; the window passes them once v_est > 5.5);
      2 rough governor: if any frame of the 0.4 s history shows |pitch| > pitch or |roll| > roll (projected gravity),
        forward cmd <= max(v_rough, v_est - dec): a gentle slow-down, never a step to v_rough (v_rough 0 = off);
      3 yaw at speed (off unless the history is smooth: |pitch| <= ypitch, |roll| <= yroll): wz * (1 + kff s) + clip(kp (wz - gyro_z), +-pmax) s, s = ramp(v_est, y0, y1);
        gyro_z = mean of the last gz_n frames of base_ang_vel z / gz_scale; result clamped to +-wz_max;
      4 forward-speed P (kv 0 = off; flat, |wz| < kvwz, cmd > 1): vx + clip(kv (vx - v_est), 0, vmax_add), <= vx_hi;
      5 turn governor (a_lat 0 = off): |wz| > turn_wz -> forward cmd <= max(a_lat / |wz|, 1) m/s (slow into sharp turns);
      6 in-place drift (k0 0 = off): forward cmd ~0 while strafing / turning -> vx - clip(k0 v_est, +-k0max).
      7 reverse speed P (kvr 0 = off): cmd < -0.5 while not moving forward -> vx + clip(kvr (vx - v_est), -vmax_add_r, 0), >= vx_lo.
    Pieces 4-7 never act on a straight 6.5 m/s command, so rows run at it reproduce the unwrapped policy exactly."""

    def __init__(self, inner: nn.Module, norm: nn.Module, estimator: nn.Module, decoder: nn.Module, history: int,
                 p: dict[str, float]) -> None:
        super().__init__()
        self.inner, self.norm, self.estimator, self.decoder = inner, norm, estimator, decoder
        self.H = int(history)
        self.n_cols = 3 * self.H
        q = dict(_SHAPER_DEF)
        q.update(p)
        self.g_off = int(q["g_off"]) if q["g_off"] >= 0 else 6 * self.H
        self.w_off = 3 * self.H
        self.vx_lo, self.vx_hi, self.vy_max, self.wz_max = q["vx_lo"], q["vx_hi"], q["vy_max"], q["wz_max"]
        self.v_rough, self.dec = q["v_rough"], q["dec"]
        self.sp, self.sr = math.sin(math.radians(q["pitch"])), math.sin(math.radians(q["roll"]))
        self.y0, self.y1, self.kff, self.kp, self.pmax = q["y0"], q["y1"], q["kff"], q["kp"], q["pmax"]
        self.gz_n, self.gz_scale = int(q["gz_n"]), q["gz_scale"]
        self.kv, self.vmax_add, self.kvwz = q["kv"], q["vmax_add"], q["kvwz"]
        self.ysp, self.ysr = math.sin(math.radians(q["ypitch"])), math.sin(math.radians(q["yroll"]))
        self.a_lat, self.turn_wz, self.k0, self.k0max = q["a_lat"], q["turn_wz"], q["k0"], q["k0max"]
        self.ywz = q["ywz"]
        self.kvr, self.vmax_add_r = q["kvr"], q["vmax_add_r"]
        self.top_lo, self.top_hi = q["top_lo"], q["top_hi"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.decoder(self.estimator(self.norm(x)))[:, 0:1] * 3.0
        vx = x[:, 0:self.n_cols:3].clamp(self.vx_lo, self.vx_hi)
        if self.top_hi > self.top_lo > 0.0:   # stretch [top_lo, top_hi] onto [top_lo, vx_hi]; >= top_hi -> vx_hi
            sc = (self.vx_hi - self.top_lo) / (self.top_hi - self.top_lo)
            vx = torch.where(vx > self.top_lo, (self.top_lo + (vx - self.top_lo) * sc).clamp(max=self.vx_hi), vx)
        vy = x[:, 1:self.n_cols:3].clamp(-self.vy_max, self.vy_max)
        wz = x[:, 2:self.n_cols:3].clamp(-self.wz_max, self.wz_max)
        g = x[:, self.g_off:self.g_off + 3 * self.H]
        rough = (g[:, 0::3].abs().amax(dim=1, keepdim=True) > self.sp) | (g[:, 1::3].abs().amax(dim=1, keepdim=True) > self.sr)
        if self.v_rough > 0.0:
            ceil = torch.maximum(torch.full_like(v, self.v_rough), v - self.dec)
            vx = torch.where(rough & (vx > ceil), ceil.expand_as(vx), vx)
        gxm = g[:, 0::3].abs().amax(dim=1, keepdim=True)
        gym = g[:, 1::3].abs().amax(dim=1, keepdim=True)
        smooth = (gxm <= self.ysp) & (gym <= self.ysr)
        s = ((v - self.y0) / max(self.y1 - self.y0, 1e-3)).clamp(0.0, 1.0) * smooth.to(x.dtype)
        if self.kff != 0.0 or self.kp != 0.0:
            gz = x[:, self.w_off + 2:self.w_off + 3 * self.H:3][:, -self.gz_n:].mean(dim=1, keepdim=True) / self.gz_scale
            wz_now = wz[:, -1:]
            s = s * (wz_now.abs() >= self.ywz).to(x.dtype)
            corr = (self.kp * (wz_now - gz)).clamp(-self.pmax, self.pmax) * s
            wz = (wz * (1.0 + self.kff * s) + corr).clamp(-self.wz_max, self.wz_max)
        if self.kv > 0.0:
            vx_now = vx[:, -1:]
            gate = ((~rough) & (wz[:, -1:].abs() < self.kvwz) & (vx_now > 1.0)).to(x.dtype)
            add = (self.kv * (vx_now - v)).clamp(0.0, self.vmax_add) * gate
            vx = torch.minimum(vx + add, torch.full_like(vx, self.vx_hi))
        if self.kvr > 0.0:
            vxr = vx[:, -1:]
            gr = ((vxr < -0.5) & (v < 0.5) & (wz[:, -1:].abs() < self.kvwz) & (~rough)).to(x.dtype)
            addr = (self.kvr * (vxr - v)).clamp(-self.vmax_add_r, 0.0) * gr
            vx = torch.maximum(vx + addr, torch.full_like(vx, self.vx_lo))
        if self.a_lat > 0.0:
            wabs = wz.abs()
            lim = (self.a_lat / wabs.clamp(min=1e-3)).clamp(min=1.0)
            vx = torch.where((wabs > self.turn_wz) & (vx > lim), lim, vx)
        if self.k0 > 0.0:
            inplace = (vx[:, -1:].abs() < 0.2) & ((vy[:, -1:].abs() > 0.2) | (wz[:, -1:].abs() > 0.2))
            vx = torch.where(inplace, vx + (-self.k0 * v).clamp(-self.k0max, self.k0max), vx)
        out = x.clone()
        out[:, 0:self.n_cols:3] = vx
        out[:, 1:self.n_cols:3] = vy
        out[:, 2:self.n_cols:3] = wz
        return self.inner(out)


def _maybe_shaper(cw: nn.Module, norm: nn.Module, estimator: nn.Module, decoder: nn.Module, history: int) -> nn.Module:
    import os

    t = os.environ.get("XT_SHAPER", "").strip()
    if not t:
        return cw
    p = {}
    for kv in t.split(","):
        if kv.strip() and kv.strip() != "on":
            k, val = kv.split("=")
            if k.strip() not in _SHAPER_DEF:
                raise ValueError(f"XT_SHAPER: unknown key {k}")
            p[k.strip()] = float(val)
    q = dict(_SHAPER_DEF)
    q.update(p)
    print("[INFO] command shaper inside the policy (stateless): " + ", ".join(f"{k}={q[k]:g}" for k in _SHAPER_DEF))
    return CommandShaper(cw, norm, estimator, decoder, history, p).eval()


def _command_window(deploy: nn.Module, sd: dict, acfg: dict, norm: nn.Module, net: nn.Module,
                    history: int) -> nn.Module:
    import os

    ov = os.environ.get("XT_CMD_WINDOW_OVERRIDE", "").strip()
    delta = float(ov) if ov else float(acfg.get("cmd_window", 0.0) or 0.0)
    if delta <= 0.0:
        return deploy
    w = {k[len("est_decoder."):]: v for k, v in sd.items() if k.startswith("est_decoder.")}
    if not w or getattr(net, "estimator", None) is None:
        raise ValueError("cmd_window needs a checkpoint with the estimator and est_decoder")
    dec = nn.Sequential(nn.Linear(w["0.weight"].shape[1], w["0.weight"].shape[0]), nn.ELU(),
                        nn.Linear(w["2.weight"].shape[1], w["2.weight"].shape[0]))
    dec.load_state_dict(w, strict=True)
    for prm in dec.parameters():
        prm.requires_grad_(False)
    fv = os.environ.get("XT_CMD_WINDOW_FREE", "").strip()
    v_free = float(fv) if fv else float(acfg.get("cmd_window_free", 2.0) if acfg.get("cmd_window_free") is not None else 2.0)
    bv = os.environ.get("XT_CMD_WINDOW_BRAKE", "").strip()
    v_brake = float(bv) if bv else float(acfg.get("cmd_window_brake", 0.0) or 0.0)
    rv = os.environ.get("XT_CMD_WINDOW_REVGUARD", "").strip()
    v_rev = float(rv) if rv else float(acfg.get("cmd_window_revguard", 0.0) or 0.0)
    print(f"[INFO] command window inside the policy: forward command <= max(estimated speed + {delta:g}, {v_free:g}) m/s"
          + (f", >= estimated speed - {v_brake:g} m/s" if v_brake > 0 else "")
          + (f", no reversal above {v_rev:g} m/s (>= min(estimated speed - {v_rev:g}, 0))" if v_rev > 0 else ""))
    cw = CommandWindow(deploy, norm, net.estimator, dec.eval(), delta, history, v_free, v_brake, v_rev).eval()
    return _maybe_shaper(cw, norm, net.estimator, dec, history)


class ActionFiltered(nn.Module):
    """Deploy wrapper: ``x -> filter(inner(x), x)`` (``inner`` = obs normaliser + PlanANet)."""

    def __init__(self, inner: nn.Module, action_filter: ButterworthActionFilter) -> None:
        super().__init__()
        self.inner = inner
        self.action_filter = action_filter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.action_filter(self.inner(x), x)
