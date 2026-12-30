"""Student actor: our Plan A network (frame-difference encoder, 3 experts, SWAQ decoder), distilled from the v9 baseline.

* ACS (v9's in-policy adaptive command scheduling): the forward command may ask for at most ACS_DELTA m/s more than the
  policy's own speed estimate; the estimate is SWAQ's next-step base velocity (first value of the reconstruction target).
* Routing: expert 0 = straight forward up to 3 m/s (and standing), expert 1 = straight forward above 3 m/s, expert 2 =
  anything else (vy, wz, body height / pitch / roll commands, reverse). Cross-entropy on the gate, each category weighted
  equally. `route_*` in the log = mean gate weight on the intended expert for that category ("routing score").
* Distillation: mean squared error to the frozen teacher's action on the same (ACS-windowed) observation. For the first
  BC_ITERS updates PPO's policy loss is off (imitation only); then the weight goes C0 -> C1 over T updates.
"""
from __future__ import annotations

import os

import torch
from rsl_rl.modules import MLP

from xterra_loco.mjlab.rl.action_filter import apply_cmd_window
from xterra_loco.mjlab.rl.plan_a_model import PlanAActorModel

VX, VY, WZ = 57, 58, 59                  # newest velocity command (term-major history, 20 frames)
POSE = slice(1197, 1200)                 # newest body height / pitch / roll command
RESID_FRAMES = 4                         # the residual head sees the base latent and this many newest frames
# speed where expert 0 hands over to expert 1 (V9D_SWITCH, default 3.0), and the width of the hand-over
SWITCH, SOFT = float(os.environ.get("V9D_SWITCH", "3.0")), 0.2


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


class DistillActor(PlanAActorModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.decoder is not None, "SWAQ (recon group) must be on: ACS reads its velocity prediction"
        assert self.mlp.num_experts == 3 and not self.mlp.has_estimator
        self.acs_delta = _f("V9D_ACS_DELTA", 2.0)
        self.bc_iters, self.c0, self.c1, self.t = int(_f("V9D_BC_ITERS", 300)), _f("V9D_C0", 2.0), _f("V9D_C1", 0.5), _f("V9D_T", 1500)
        self.route_coef = _f("V9D_ROUTE", 0.2)
        teacher = torch.jit.load(os.environ["V9D_TEACHER"], map_location="cpu").eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self._teacher = [teacher]            # in a list: not a submodule, so it is neither saved nor exported
        # V9D_TUNE=1 (2026-11-30, minor tuning of v9d3b it1800): input / target normalisers frozen, and no distillation on
        # body-pose, small sideways and standing commands, where the teacher itself is weak
        self.tune = os.environ.get("V9D_TUNE", "0") == "1"
        # V9D_TEACHER_SLOW (2026-11-30, two-teacher distillation): this teacher labels straight-forward commands up to
        # SWITCH (and standing); V9D_TEACHER labels the rest (faster, reverse, sideways, yaw, body pose). Both are full
        # TorchScript policies taking the raw observation (here: command-calibrated wrappers).
        self.mix = bool(os.environ.get("V9D_TEACHER_SLOW"))
        if self.mix:
            slow = torch.jit.load(os.environ["V9D_TEACHER_SLOW"], map_location="cpu").eval()
            for p in slow.parameters():
                p.requires_grad_(False)
            self._slow = [slow]
            print(f"[v9d] slow teacher {os.environ['V9D_TEACHER_SLOW']} for straight commands up to {SWITCH} m/s", flush=True)
        if self.tune:
            self.obs_normalizer.until = 0
            self.recon_normalizer.until = 0
        # V9D_RESID = action | obs | latent: the loaded policy is frozen and only a small head (zero output at start)
        # trains. It sees the base latent and the newest frames, and adds a bounded correction to the action (before the
        # action filter), to every history frame of the observation the base reads, or (ZPRL) to the 64-value latent
        # before the gate and experts.
        self.resid_mode = os.environ.get("V9D_RESID", "")
        assert self.resid_mode in ("", "action", "obs", "latent"), self.resid_mode
        if self.resid_mode:
            frame = self.mlp.frame_dim
            latent = [m for m in self.mlp.encoder.modules() if isinstance(m, torch.nn.Linear)][-1].out_features
            out = {"action": self.distribution.output_dim, "obs": frame, "latent": latent}[self.resid_mode]
            self.resid = MLP(latent + RESID_FRAMES * frame, out, [256, 128], "elu")
            last = [m for m in self.resid.modules() if isinstance(m, torch.nn.Linear)][-1]
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)
            scale = _f("V9D_RESID_SCALE", {"action": 0.3, "obs": 0.5, "latent": 1.0}[self.resid_mode])
            self.register_buffer("resid_scale", torch.tensor(scale))
            for name, p in self.named_parameters():
                p.requires_grad_(name.startswith(("resid.", "distribution.")))
            n_train = sum(p.numel() for n_, p in self.named_parameters() if p.requires_grad)
            print(f"[v9d] {self.resid_mode} residual, scale {scale}; base frozen; trainable actor parameters {n_train}", flush=True)
        print(f"[v9d] teacher {os.environ['V9D_TEACHER']}; ACS +{self.acs_delta} m/s; imitation-only {self.bc_iters} it, "
              f"distill {self.c0} -> {self.c1} over {self.t:.0f}; routing x{self.route_coef}", flush=True)

    # ------------------------------------------------------------------ ACS
    def speed_estimate(self, raw: torch.Tensor) -> torch.Tensor:
        h, _ = self.mlp.encode(self.obs_normalizer(raw))
        rn = self.recon_normalizer
        return self.decoder(h)[:, 0:1] * (rn._std[:, 0:1] + rn.eps) + rn._mean[:, 0:1]

    def windowed(self, raw: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            v = self.speed_estimate(raw)
        return apply_cmd_window(raw, v, self.acs_delta, 3 * self.mlp.history)

    # ------------------------------------------------------------------ forward
    def policy(self, x: torch.Tensor):
        """Normalised (ACS-windowed) observation -> (mean action before the action filter, gate weights, base latent)."""
        h, frames = self.mlp.encode(x)
        if not self.resid_mode:
            mu, w = self.mlp.heads(h, frames[:, -1], raw_x=x, frames=frames)
            return mu, w, h
        r = self.resid_scale * torch.tanh(self.resid(torch.cat([h, frames[:, -RESID_FRAMES:].flatten(1)], dim=-1)))
        if self.resid_mode == "action":
            mu, w = self.mlp.heads(h, frames[:, -1], raw_x=x, frames=frames)
            return mu + r, w, h
        if self.resid_mode == "latent":
            mu, w = self.mlp.heads(h + r, frames[:, -1], raw_x=x, frames=frames)
            return mu, w, h
        y = x.clone()
        y[:, self.mlp.frame_index.reshape(-1)] = (frames + r[:, None, :]).flatten(1)
        h2, frames2 = self.mlp.encode(y)
        mu, w = self.mlp.heads(h2, frames2[:, -1], raw_x=y, frames=frames2)
        return mu, w, h

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
        raw = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        raw_w = self.windowed(raw)
        x = self.obs_normalizer(raw_w)
        mu, w, h = self.policy(x)
        if self.action_filter.cutoff_hz > 0.0:          # v9's in-network Butterworth (V9D_FILTER_HZ), as v9 trained it
            mu = self.action_filter(mu, raw)            # reads the last two applied actions from the (unwindowed) history
        self.last_latent, self.last_gate, self.last_mu, self.last_raw_w = h, w, mu, raw_w
        if stochastic_output:
            self.distribution.update(mu)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mu)

    def mirror_loss(self, obs):
        raw = torch.cat([obs[g] for g in self.obs_groups], dim=-1) if not torch.is_tensor(obs) else obs
        if not self.resid_mode:
            return super().mirror_loss(self.windowed(raw))
        x = self.obs_normalizer(self.windowed(raw))
        op, os_, ap, as_ = self.mirror_maps(x.device)
        mu = self.policy(x)[0]
        mirrored = self.policy(x[:, op] * os_)[0]
        return torch.mean(torch.square(mu - mirrored[:, ap] * as_))

    # ------------------------------------------------------------------ losses (called by PlanAPPO.update)
    @staticmethod
    def route_targets(raw_w: torch.Tensor):
        vx, vy, wz = raw_w[:, VX], raw_w[:, VY], raw_w[:, WZ]
        pose = raw_w[:, POSE]
        other = ((vy.abs() > 0.1) | (wz.abs() > 0.1) | (vx < -0.1) | (pose[:, 0].abs() > 0.03)
                 | (pose[:, 1].abs() > 0.05) | (pose[:, 2].abs() > 0.05))
        s = torch.sigmoid((vx - SWITCH) / SOFT)
        t = torch.stack([1.0 - s, s, torch.zeros_like(s)], dim=-1)
        t = torch.where(other[:, None], t.new_tensor([0.0, 0.0, 1.0]).expand_as(t), t)
        cats = {"slow": ~other & (vx <= SWITCH), "fast": ~other & (vx > SWITCH), "other": other}
        return t, cats

    def ppo_scale(self, iteration: int) -> float:
        return 0.0 if iteration <= self.bc_iters else 1.0

    def aux_loss(self, iteration: int):
        raw_w, mu, w = self.last_raw_w, self.last_mu, self.last_gate
        teacher = self._teacher[0]
        if next(iter(teacher.buffers()), mu).device != mu.device:
            self._teacher[0] = teacher = teacher.to(mu.device)
        with torch.no_grad():
            target = teacher(raw_w)
        t, cats = self.route_targets(raw_w)
        if self.mix:
            slow = self._slow[0]
            if next(iter(slow.buffers()), mu).device != mu.device:
                self._slow[0] = slow = slow.to(mu.device)
            with torch.no_grad():
                target = torch.where(cats["slow"][:, None], slow(raw_w), target)
        if self.tune and not self.mix:
            pose, vy = raw_w[:, POSE], raw_w[:, VY].abs()
            standing = (raw_w[:, VX].abs() < 0.05) & (vy < 0.05) & (raw_w[:, WZ].abs() < 0.05)
            keep = ~((pose[:, 0].abs() > 0.03) | (pose[:, 1].abs() > 0.05) | (pose[:, 2].abs() > 0.05)
                     | ((vy > 0.1) & (vy < 0.7)) | standing)
            distill = ((mu - target).pow(2).mean(-1) * keep).sum() / keep.sum().clamp(min=1)
        else:
            distill = (mu - target).pow(2).mean()
        coef = self.c0 + (self.c1 - self.c0) * min(max((iteration - self.bc_iters) / max(self.t, 1.0), 0.0), 1.0)
        ce = -(t * w.clamp(min=1e-8).log()).sum(-1)
        route = sum((ce * m).sum() / m.sum().clamp(min=1) for m in cats.values()) / 3.0
        info = {"distill": float(distill.detach()), "distill_coef": coef, "route_ce": float(route.detach())}
        want = {"slow": 0, "fast": 1, "other": 2}
        with torch.no_grad():
            for name, m in cats.items():
                n = m.sum().clamp(min=1)
                info[f"route_{name}"] = float((w[:, want[name]] * m).sum() / n)
                info[f"share_{name}"] = float(m.float().mean())
        return coef * distill + self.route_coef * route, info
