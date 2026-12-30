"""Plan A actor: stateless history encoder + soft mixture-of-experts + SWAQ decoder.

See ``PLAN_A.md`` section 3.3. The deployed function is a PURE function of the
stacked term-major history (no hidden state), so it fits the xTerra evaluator
contract (one call per 20 ms tick on the ``deploy.yaml`` history window):

    x (H*F, term-major)  --obs_normalizer-->  encoder  -->  h_t (latent_dim)
    z = [h_t, o_t]       (o_t = newest normalized frame, the direct pathway)
    w = softmax(gate(z))                      (K soft weights, dense routing)
    mu = sum_k w_k * expert_k(z)              (16-D mean action)

Training-only pieces live OUTSIDE ``self.mlp`` so the export never carries them:

* ``decoder``: h_t -> y_hat_{t+1} (SWAQ next-step privileged reconstruction).
* ``recon_normalizer``: running mean/std of the target (the diagonal ``W``).

``self.mlp`` is :class:`PlanANet`; it is TorchScript-able and is what
``as_jit`` / the sim2sim loader run at inference.
"""

from __future__ import annotations

import copy
import os
import math

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable

from .action_filter import ButterworthActionFilter, apply_cmd_window

# 3 command + 3 ang_vel + 3 gravity + 16 joint_pos + 16 joint_vel + 16 actions
# + 3 pose_commands -- the dhav1w one-step frame, in obs-term order.
DHAV1W_TERM_DIMS: tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3)
EST_TARGET_DIM = 3 + 36 + 4   # base lin vel + 4 wheels x 9 terrain patch heights + 4 wheel frictions


def term_major_frame_index(term_dims: tuple[int, ...] | list[int], history: int) -> torch.Tensor:
    """Index that re-lays a term-major vector as ``[history, frame]`` oldest-first.

    mjlab stacks each term's own frames contiguously (oldest -> newest), so term
    ``j`` (width ``d_j``) starts at ``history * sum(d_<j)`` and frame ``k`` of it
    sits at ``+ k * d_j``. ``x[:, idx].view(B, history, F)`` gives frame-major.
    """
    idx = []
    for k in range(history):
        off = 0
        for d in term_dims:
            idx.extend(range(off + k * d, off + (k + 1) * d))
            off += history * d
    return torch.tensor(idx, dtype=torch.long)


class PlanANet(nn.Module):
    """Deployed network: normalized history -> mean action. Scriptable."""

    def __init__(
        self,
        obs_dim: int,
        output_dim: int,
        term_dims: tuple[int, ...],
        encoder_type: str = "mlp",
        encoder_hidden_dims: tuple[int, ...] = (512, 256),
        latent_dim: int = 64,
        gru_hidden_dim: int = 128,
        num_experts: int = 3,
        expert_hidden_dims: tuple[int, ...] = (256, 128),
        gate_hidden_dims: tuple[int, ...] = (64, 32),
        activation: str = "elu",
        # Extra experts & estimator plumbing (Branch C2 / D)
        has_estimator: bool = False,
        estimator_hidden_dims: tuple[int, ...] = (128, 64),
        estimator_dim: int = 16,
        has_terrain_expert: bool = False,
        terrain_expert_hidden_dims: tuple[int, ...] = (256, 128),
        has_recovery_expert: bool = False,
        recovery_expert_hidden_dims: tuple[int, ...] = (256, 128),
    ) -> None:
        super().__init__()
        frame_dim = int(sum(term_dims))
        if obs_dim % frame_dim:
            raise ValueError(f"actor obs {obs_dim} not a multiple of frame width {frame_dim}")
        self.history = obs_dim // frame_dim
        self.frame_dim = frame_dim
        self.num_experts = num_experts
        self.output_dim = output_dim
        self.encoder_type = encoder_type
        self.has_estimator = has_estimator
        self.estimator_dim = estimator_dim if has_estimator else 0
        self.has_terrain_expert = has_terrain_expert
        self.has_recovery_expert = has_recovery_expert

        self.register_buffer(
            "frame_index", term_major_frame_index(term_dims, self.history), persistent=False
        )
        self.use_gru = encoder_type == "gru"
        if encoder_type == "gru":
            self.gru = nn.GRU(frame_dim, gru_hidden_dim, batch_first=True)
            self.encoder = MLP(gru_hidden_dim, latent_dim, list(encoder_hidden_dims[-1:]), activation)
        elif encoder_type in ("mlp", "fd_mlp"):
            self.gru = None
            self.encoder = MLP(obs_dim, latent_dim, list(encoder_hidden_dims), activation)
        else:
            raise ValueError(f"unknown encoder_type {encoder_type!r}")

        # Estimator head: small MLP operating on raw normalized observations
        if self.has_estimator:
            self.estimator = MLP(obs_dim, self.estimator_dim, list(estimator_hidden_dims), activation)
            # Zero-init adapters let the (trainable) main gate and expert 3 read the estimator
            # without changing any frozen weight or any warm-start tensor shape.
            self.est_to_gate = nn.Linear(self.estimator_dim, num_experts)
            self.est_to_e3 = nn.Linear(self.estimator_dim, output_dim)
            for _m in (self.est_to_gate, self.est_to_e3):
                nn.init.zeros_(_m.weight)
                nn.init.zeros_(_m.bias)
        else:
            self.estimator = None
            self.est_to_gate = None
            self.est_to_e3 = None

        head_in = latent_dim + frame_dim
        self.gate = MLP(head_in, num_experts, list(gate_hidden_dims), activation)
        self.experts = nn.ModuleList(
            [MLP(head_in, output_dim, list(expert_hidden_dims), activation) for _ in range(num_experts)]
        )
        # Start with a near-uniform gate so no expert is starved at init.
        last = [m for m in self.gate.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

        # Terrain expert: same widths as the base experts (so it can be cloned from one) + extra inputs: [h, o_t, est, d1, d2]
        # finite-difference features over last 3 frames: d1 = o_t - o_t1, d2 = o_t - 2*o_t1 + o_t2
        extra_fd_dim = 2 * frame_dim  # d1 and d2
        terrain_in = head_in + self.estimator_dim + extra_fd_dim
        if self.has_terrain_expert:
            self.terrain_expert = MLP(terrain_in, output_dim, list(terrain_expert_hidden_dims), activation)
            self.terrain_gate = MLP(head_in + self.estimator_dim, 1, list(gate_hidden_dims), activation)
            # Initialize terrain gate bias to -6.0 (~0.25% open) so gate can learn to open with healthy gradients
            last_tg = [m for m in self.terrain_gate.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last_tg.weight)
            # v16 lock-and-grow: XT_SIDE_GATE_BIAS (default -6 = 0.25 % open; -4 = 1.8 %) so a frozen-base fine-tune can open it
            nn.init.constant_(last_tg.bias, float(os.environ.get("XT_SIDE_GATE_BIAS", "-6.0")))
        else:
            self.terrain_expert = None
            self.terrain_gate = None

        # Recovery expert: driven by orientation / extra features
        if self.has_recovery_expert:
            self.recovery_expert = MLP(terrain_in, output_dim, list(recovery_expert_hidden_dims), activation)
            self.recovery_gate = MLP(head_in + self.estimator_dim, 1, list(gate_hidden_dims), activation)
            last_rg = [m for m in self.recovery_gate.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last_rg.weight)
            nn.init.constant_(last_rg.bias, -6.0)
        else:
            self.recovery_expert = None
            self.recovery_gate = None


    @torch.jit.unused
    def clone_extra_from_expert(self, src: int = 1, dst_indices: tuple[int, ...] | list[int] = (3, 4)) -> list[str]:
        """Initialise the terrain / recovery experts and any extra MoE experts (e.g. expert 3, 4)
        as copies of ``experts[src]`` (call AFTER the warm start has loaded the donor)."""
        done = []
        if src >= len(self.experts):
            return done
        srcm = self.experts[src]
        s_lin = [m for m in srcm.modules() if isinstance(m, nn.Linear)]
        with torch.no_grad():
            grown = []
            for di in dst_indices:
                if di < len(self.experts) and di != src:
                    dst = self.experts[di]
                    d_lin = [m for m in dst.modules() if isinstance(m, nn.Linear)]
                    if len(d_lin) == len(s_lin):
                        for a, b in zip(s_lin, d_lin):
                            b.weight.copy_(a.weight)
                            b.bias.copy_(a.bias)
                        done.append(f"expert_{di}")
                        grown.append(di)
            if grown:
                # Net2Net gate split: every copy gets the source's gate row, and the source and its
                # copies share its softmax mass (-log(n) on each bias), so the mixture output is
                # unchanged at the switch and each copy starts with a real gate share.
                g_lin = [m for m in self.gate.modules() if isinstance(m, nn.Linear)][-1]
                n = 1 + len(grown)
                b_src = g_lin.bias[src] - math.log(n)
                for di in grown:
                    g_lin.weight[di].copy_(g_lin.weight[src])
                    g_lin.bias[di] = b_src
                g_lin.bias[src] = b_src
                est_g = getattr(self, "est_to_gate", None)
                if est_g is not None:
                    for di in grown:
                        est_g.weight[di].copy_(est_g.weight[src])
                        est_g.bias[di] = est_g.bias[src]
                done.append(f"gate_split(src={src}, n={n})")
            for name in ("terrain_expert", "recovery_expert"):
                dst = getattr(self, name, None)
                if dst is None:
                    continue
                d_lin = [m for m in dst.modules() if isinstance(m, nn.Linear)]
                if len(d_lin) != len(s_lin):
                    continue
                ok = True
                for i, (a, b) in enumerate(zip(s_lin, d_lin)):
                    if a.out_features != b.out_features:
                        ok = False
                        break
                    if i == 0:
                        b.weight.zero_()
                        b.weight[:, : a.in_features].copy_(a.weight)
                    else:
                        if a.in_features != b.in_features:
                            ok = False
                            break
                        b.weight.copy_(a.weight)
                    b.bias.copy_(a.bias)
                if ok:
                    done.append(name)
        return done

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(h_t, frames)``; ``frames`` is ``[B, H, F]`` oldest-first."""
        frames = x[:, self.frame_index].view(x.shape[0], self.history, self.frame_dim)
        if self.gru is not None:
            out, _ = self.gru(frames)
            h = self.encoder(out[:, -1])
        elif self.encoder_type == "fd_mlp":
            if self.history >= 3:
                o_t = frames[:, -1]
                o_t1 = frames[:, -2]
                o_t2 = frames[:, -3]
                d1 = o_t - o_t1
                d2 = o_t - 2.0 * o_t1 + o_t2
                rest = frames[:, :-3].flatten(1) if self.history > 3 else torch.empty((x.shape[0], 0), device=x.device)
                feats = torch.cat([o_t, d1, d2, rest], dim=-1)
            else:
                feats = x
            h = self.encoder(feats)
        else:
            h = self.encoder(x)
        return h, frames

    def heads(
        self,
        h: torch.Tensor,
        newest: torch.Tensor,
        raw_x: torch.Tensor | None = None,
        frames: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([h, newest], dim=-1)
        est = self.estimator(raw_x) if (self.has_estimator and self.estimator is not None and raw_x is not None) else None
        logits = self.gate(z)
        if est is not None and self.est_to_gate is not None:
            logits = logits + self.est_to_gate(est)
        w = torch.softmax(logits, dim=-1)  # [B, K]
        o_list = []
        for i, e in enumerate(self.experts):
            o = e(z)
            if i == 2 and est is not None and self.est_to_e3 is not None:
                o = o + self.est_to_e3(est)
            o_list.append(o)
        outs = torch.stack(o_list, dim=-1)  # [B, A, K]
        mu = (outs * w.unsqueeze(1)).sum(dim=-1)

        # Extra experts integration via sigmoid gating (preserves exact base MoE mixture)
        if self.has_terrain_expert and self.terrain_expert is not None and frames is not None:
            # Short-horizon finite differences from last 3 frames
            o_t = frames[:, -1]
            o_t1 = frames[:, -2] if frames.shape[1] >= 2 else o_t
            o_t2 = frames[:, -3] if frames.shape[1] >= 3 else o_t1
            d1 = o_t - o_t1
            d2 = o_t - 2.0 * o_t1 + o_t2

            feat_parts = [z]
            if est is not None:
                feat_parts.append(est)
            feat_parts.extend([d1, d2])
            z_terr = torch.cat(feat_parts, dim=-1)

            gate_in = torch.cat([z, est], dim=-1) if est is not None else z
            s_terr = torch.sigmoid(self.terrain_gate(gate_in))  # [B, 1]
            mu_terr = self.terrain_expert(z_terr)
            mu = (1.0 - s_terr) * mu + s_terr * mu_terr

        if self.has_recovery_expert and self.recovery_expert is not None and frames is not None:
            o_t = frames[:, -1]
            o_t1 = frames[:, -2] if frames.shape[1] >= 2 else o_t
            o_t2 = frames[:, -3] if frames.shape[1] >= 3 else o_t1
            d1 = o_t - o_t1
            d2 = o_t - 2.0 * o_t1 + o_t2

            feat_parts = [z]
            if est is not None:
                feat_parts.append(est)
            feat_parts.extend([d1, d2])
            z_rec = torch.cat(feat_parts, dim=-1)

            gate_in = torch.cat([z, est], dim=-1) if est is not None else z
            s_rec = torch.sigmoid(self.recovery_gate(gate_in))  # [B, 1]
            mu_rec = self.recovery_expert(z_rec)
            mu = (1.0 - s_rec) * mu + s_rec * mu_rec

        return mu, w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, frames = self.encode(x)
        mu, _ = self.heads(h, frames[:, -1], raw_x=x, frames=frames)
        return mu



class PlanAActorModel(MLPModel):
    """rsl_rl-compatible stochastic actor wrapping :class:`PlanANet`.

    Registered as ``class_name: xterra_loco.mjlab.rl.plan_a_model:PlanAActorModel``.
    Caches ``last_latent`` / ``last_gate`` from the most recent forward pass so the
    PPO subclass can add the reconstruction and gate losses without a second
    encoder pass.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),  # = expert_hidden_dims
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict | None = None,
        term_dims: tuple[int, ...] | list[int] = DHAV1W_TERM_DIMS,
        encoder_type: str = "mlp",
        encoder_hidden_dims: tuple[int, ...] | list[int] = (512, 256),
        latent_dim: int = 64,
        gru_hidden_dim: int = 128,
        num_experts: int = 3,
        gate_hidden_dims: tuple[int, ...] | list[int] = (64, 32),
        recon_group: str | None = "recon",
        decoder_hidden_dims: tuple[int, ...] | list[int] = (128, 128),
        # Extra experts configuration
        has_estimator: bool = False,
        estimator_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        estimator_dim: int = 16,
        has_terrain_expert: bool = False,
        terrain_expert_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        has_recovery_expert: bool = False,
        recovery_expert_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        # 2-pole Butterworth low-pass on the mean action, inside the network (rl/action_filter.py, from branch
        # vivekananda_butterworth_filter). 0 Hz = identity; it has no parameters, so old checkpoints load.
        action_filter_hz: float = 0.0,
        action_filter_dt: float = 0.02,
        # adaptive command scheduling inside the policy: forward command <= estimated speed + cmd_window (0 = off)
        cmd_window: float = 0.0,
        cmd_window_free: float = 2.0,   # the window never closes below this speed (commands <= it pass untouched)
        cmd_window_brake: float = 0.0,  # v14 braking mirror (action_filter.apply_cmd_window v_brake; 0 = off)
        **_unused,
    ) -> None:
        nn.Module.__init__(self)
        self.cmd_window = float(cmd_window)
        self.cmd_window_free = float(cmd_window_free)
        self.cmd_window_brake = float(cmd_window_brake)
        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)
        self.obs_normalization = obs_normalization
        self.obs_normalizer = EmpiricalNormalization(self.obs_dim) if obs_normalization else nn.Identity()

        if distribution_cfg is not None:
            distribution_cfg = dict(distribution_cfg)
            dist_class: type[Distribution] = resolve_callable(distribution_cfg.pop("class_name"))  # type: ignore
            self.distribution: Distribution | None = dist_class(output_dim, **distribution_cfg)
            net_out = self.distribution.input_dim
        else:
            self.distribution = None
            net_out = output_dim
        if net_out != output_dim:
            raise ValueError("PlanAActorModel supports state-independent std only (std_type scalar/log)")

        self.mlp = PlanANet(
            self.obs_dim,
            output_dim,
            tuple(term_dims),
            encoder_type=encoder_type,
            encoder_hidden_dims=tuple(encoder_hidden_dims),
            latent_dim=latent_dim,
            gru_hidden_dim=gru_hidden_dim,
            num_experts=num_experts,
            expert_hidden_dims=tuple(hidden_dims),
            gate_hidden_dims=tuple(gate_hidden_dims),
            activation=activation,
            has_estimator=has_estimator,
            estimator_hidden_dims=tuple(estimator_hidden_dims),
            estimator_dim=estimator_dim,
            has_terrain_expert=has_terrain_expert,
            terrain_expert_hidden_dims=tuple(terrain_expert_hidden_dims),
            has_recovery_expert=has_recovery_expert,
            recovery_expert_hidden_dims=tuple(recovery_expert_hidden_dims),
        )

        self.keep_pre = False   # v8: set by PlanAPPO around the loss forward
        self.last_pre = None
        self.action_filter = ButterworthActionFilter(
            float(action_filter_hz), float(action_filter_dt), tuple(term_dims), self.obs_dim // sum(term_dims))

        # SWAQ decoder (training only; not part of self.mlp / the export).
        self.recon_group = recon_group if (recon_group and recon_group in obs.keys()) else None
        if self.recon_group is not None:
            recon_dim = int(obs[self.recon_group].shape[-1])
            self.decoder = MLP(latent_dim, recon_dim, list(decoder_hidden_dims), activation)
            self.recon_normalizer = EmpiricalNormalization(recon_dim)
        else:
            self.decoder = None
            self.recon_normalizer = None

        # Estimator supervision head (training only, not exported): estimator latent ->
        # [base lin vel (3), wheel-terrain patches (36), wheel friction (4)] privileged targets.
        if has_estimator:
            self.est_decoder = MLP(estimator_dim, EST_TARGET_DIM, [64], activation)
        else:
            self.est_decoder = None

        self.last_latent: torch.Tensor | None = None
        self.last_gate: torch.Tensor | None = None
        self.last_est: torch.Tensor | None = None

    def mirror_maps(self, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(obs perm, obs sign, action perm, action sign) for the flat term-major actor history (raw or normalised)."""
        if not hasattr(self, "_mirror_obs_perm"):
            op, os_, ap, as_ = dhav1w_mirror_maps(DHAV1W_TERM_DIMS, self.mlp.history)
            self._mirror_obs_perm, self._mirror_obs_sign = op.to(device), os_.to(device)
            self._mirror_act_perm, self._mirror_act_sign = ap.to(device), as_.to(device)
        return self._mirror_obs_perm, self._mirror_obs_sign, self._mirror_act_perm, self._mirror_act_sign

    def mirror_loss(self, obs: torch.Tensor | TensorDict) -> torch.Tensor:
        """Auxiliary loss enforcing left/right mirror symmetry on actor outputs."""
        x = self.get_latent(obs) if isinstance(obs, (TensorDict, dict)) else obs
        if not hasattr(self, "_mirror_obs_perm"):
            op, os_, ap, as_ = dhav1w_mirror_maps(DHAV1W_TERM_DIMS, self.mlp.history)
            self._mirror_obs_perm = op.to(x.device)
            self._mirror_obs_sign = os_.to(x.device)
            self._mirror_act_perm = ap.to(x.device)
            self._mirror_act_sign = as_.to(x.device)

        norm_x = self.obs_normalizer(x) if self.obs_normalization else x
        h, frames = self.mlp.encode(norm_x)
        mu_orig, _ = self.mlp.heads(h, frames[:, -1], raw_x=norm_x, frames=frames)

        norm_xm = norm_x[:, self._mirror_obs_perm] * self._mirror_obs_sign
        hm, frames_m = self.mlp.encode(norm_xm)
        mu_mirr, _ = self.mlp.heads(hm, frames_m[:, -1], raw_x=norm_xm, frames=frames_m)
        mu_mirr_unmirr = mu_mirr[:, self._mirror_act_perm] * self._mirror_act_sign
        return torch.mean(torch.square(mu_orig - mu_mirr_unmirr))

    # ------------------------------------------------------------- forward
    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        x = self.get_latent(obs)
        x_net = x
        if self.cmd_window > 0.0:
            # the estimate comes from the UNLIMITED input (also what the estimator is supervised on, last_est below) and is
            # detached: PPO must not be able to raise the estimate to open the window
            with torch.no_grad():
                v_est = self.est_decoder(self.mlp.estimator(x))[:, 0:1] * 3.0
            raw = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
            x_net = self.obs_normalizer(apply_cmd_window(raw, v_est, self.cmd_window, 3 * self.mlp.history,
                                                         self.cmd_window_free, self.cmd_window_brake))
        h, frames = self.mlp.encode(x_net)
        mu, w = self.mlp.heads(h, frames[:, -1], raw_x=x_net, frames=frames)
        if self.action_filter.cutoff_hz > 0.0 or self.action_filter.bounded:
            _raw = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
            if self.keep_pre:
                self.last_pre = self.action_filter.filtered(mu, _raw)
            mu = self.action_filter(mu, _raw)
        self.last_latent = h
        self.last_gate = w
        if self.est_decoder is not None and self.mlp.estimator is not None:
            self.last_est = self.mlp.estimator(x)

        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mu)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mu)
        return mu

    # ---------------------------------------------------------- aux losses
    def reconstruction_loss(self, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``||W (y_{t+1} - y_hat)||^2`` on the cached latent; ``mask`` [B] in {0,1}."""
        assert self.decoder is not None and self.last_latent is not None
        y = self.recon_normalizer(target)
        y_hat = self.decoder(self.last_latent)
        err = (y_hat - y).pow(2).mean(dim=-1)
        return (err * mask).sum() / mask.sum().clamp(min=1.0)

    def estimator_loss(self, recon_target: torch.Tensor) -> torch.Tensor:
        """Smooth-L1 between the decoded estimator latent and privileged targets taken from the
        (noise-free) ``recon`` group: base lin vel [0:3], wheel_terrain [67:103], wheel_friction
        [111:115]. Scales are fixed so no running statistic is needed."""
        assert self.est_decoder is not None and self.last_est is not None
        tgt = torch.cat(
            [recon_target[:, 0:3] / 3.0, recon_target[:, 67:103] / 0.1, recon_target[:, 111:115]], dim=-1
        )
        return torch.nn.functional.smooth_l1_loss(self.est_decoder(self.last_est), tgt.detach())

    def gate_losses(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(balance, sample_entropy)`` for the cached gate weights.

        balance = KL(mean_b w || uniform) -- zero iff experts are used equally
        over the batch; sample_entropy = mean_b H(w_b) -- low = confident routing.
        """
        w = self.last_gate
        assert w is not None
        k = w.shape[-1]
        p = w.mean(dim=0).clamp(min=1e-8)
        balance = (p * (p * k).log()).sum()
        ent = -(w.clamp(min=1e-8).log() * w).sum(dim=-1).mean()
        return balance, ent

    # --------------------------------------------------------------- export
    def as_jit(self) -> nn.Module:
        return _PlanAInference(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        m = _PlanAInference(self)
        m.verbose = verbose  # type: ignore[attr-defined]
        return m


class _PlanAInference(nn.Module):
    """Deterministic deploy module: flat term-major history -> 16-D mean action."""

    is_recurrent: bool = False

    def __init__(self, model: PlanAActorModel) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.net = copy.deepcopy(model.mlp)
        self.action_filter = copy.deepcopy(model.action_filter)
        self.input_size = model.obs_dim
        self.cmd_window = float(model.cmd_window)
        self.cmd_window_free = float(getattr(model, "cmd_window_free", 2.0))
        self.cmd_window_brake = float(getattr(model, "cmd_window_brake", 0.0))
        self.n_cmd_cols = 3 * int(model.mlp.history)
        self.est_decoder = copy.deepcopy(model.est_decoder) if model.cmd_window > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_net = x
        if self.cmd_window > 0.0:
            v = self.est_decoder(self.net.estimator(self.obs_normalizer(x)))[:, 0:1] * 3.0
            x_net = apply_cmd_window(x, v, self.cmd_window, self.n_cmd_cols, self.cmd_window_free,
                                     self.cmd_window_brake)
        return self.action_filter(self.net(self.obs_normalizer(x_net)), x)

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


# ----------------------------------------------------------------------
# Per-dimension std bounds (v3 stages III/IV, PLAN_A.md 5.1-5.2)
# ----------------------------------------------------------------------
from rsl_rl.modules.distribution import GaussianDistribution  # noqa: E402
from torch.distributions import Normal  # noqa: E402


class ClampedGaussianDistribution(GaussianDistribution):
    """Gaussian with PER-DIMENSION std bounds and initial std.

    v3's single (0.1, 4.0) range let the wheel std drift 0.36 -> 2.18: at top
    speed the wheel action saturates the +-45 rad/s clip, its reward gradient
    is zero, and the entropy bonus grows the std unopposed (the free-entropy
    channel rl_cfg.py warns about). Bounding wheels at 0.6 (x5 = 3 rad/s of
    target noise) closes it; legs keep (0.1, 1.0).
    """

    def __init__(self, output_dim: int, init_std=1.0, std_min=0.1, std_max=1.0, **kw):
        kw.pop("std_range", None)
        super().__init__(output_dim, init_std=1.0, std_range=(1e-6, 1e6), std_type="scalar", **kw)
        as_vec = lambda v: torch.as_tensor(v, dtype=torch.float32).expand(output_dim).clone()  # noqa: E731
        self.register_buffer("std_lo", as_vec(std_min), persistent=False)
        self.register_buffer("std_hi", as_vec(std_max), persistent=False)
        with torch.no_grad():
            self.std_param.copy_(torch.minimum(torch.maximum(as_vec(init_std), self.std_lo), self.std_hi))

    def update(self, mlp_output: torch.Tensor) -> None:
        std = torch.minimum(torch.maximum(self.std_param, self.std_lo), self.std_hi)
        self._distribution = Normal(mlp_output, std)


# ----------------------------------------------------------------------
# Left/right mirror averaging at inference (RUNS.md "mirror-averaged policy")
# ----------------------------------------------------------------------
# DHAV-1W joint order per leg: (hip, thigh, calf, wheel), legs FL, FR, RL, RR.
# All joint axes are identical on both sides (hip about +x; thigh/calf/wheel
# about +y), so the y-reflection maps FL<->FR, RL<->RR, NEGATES hips (rotation
# about x) and keeps thigh/calf/wheel signs (rotation about y). Verified by
# forward kinematics: mirrored poses give exactly mirrored wheel poses.
_JOINT_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)
_JOINT_SIGN = tuple(-1.0 if i % 4 == 0 else 1.0 for i in range(16))
# Per-term mirror for the 60-D frame (DHAV1W_TERM_DIMS order):
#   command (vx, vy, wz) -> (vx, -vy, -wz)
#   base_ang_vel (wx, wy, wz) -> (-wx, wy, -wz)    (pseudo-vector)
#   projected_gravity (gx, gy, gz) -> (gx, -gy, gz)
#   joint_pos / joint_vel / last_action: _JOINT_PERM, _JOINT_SIGN
#   pose command (height, pitch, roll) -> (height, pitch, -roll)
DHAV1W_TERM_MIRROR: tuple[tuple[tuple[int, ...], tuple[float, ...]], ...] = (
    ((0, 1, 2), (1.0, -1.0, -1.0)),
    ((0, 1, 2), (-1.0, 1.0, -1.0)),
    ((0, 1, 2), (1.0, -1.0, 1.0)),
    (_JOINT_PERM, _JOINT_SIGN),
    (_JOINT_PERM, _JOINT_SIGN),
    (_JOINT_PERM, _JOINT_SIGN),
    ((0, 1, 2), (1.0, 1.0, -1.0)),
)


def dhav1w_mirror_maps(
    term_dims: tuple[int, ...] | list[int] = DHAV1W_TERM_DIMS, history: int = 20
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(obs_perm, obs_sign, act_perm, act_sign) for a TERM-MAJOR stacked history:
    mirrored[i] = sign[i] * x[perm[i]]."""
    assert tuple(term_dims) == DHAV1W_TERM_DIMS, f"mirror spec is for {DHAV1W_TERM_DIMS}, got {term_dims}"
    perm, sign, off = [], [], 0
    for d, (p, s) in zip(term_dims, DHAV1W_TERM_MIRROR):
        for k in range(history):
            base = off + k * d
            perm.extend(base + i for i in p)
            sign.extend(s)
        off += history * d
    return (
        torch.tensor(perm, dtype=torch.long),
        torch.tensor(sign, dtype=torch.float32),
        torch.tensor(_JOINT_PERM, dtype=torch.long),
        torch.tensor(_JOINT_SIGN, dtype=torch.float32),
    )


class MirrorAveraged(nn.Module):
    """a(o) = 1/2 [pi(o) + M_a pi(M_o o)]: exactly left/right equivariant, so at
    zero lateral/yaw command in a symmetric state it cannot hold a yaw bias.
    Same input/output contract as the wrapped deploy module. Scriptable."""

    def __init__(self, deploy: nn.Module, term_dims=DHAV1W_TERM_DIMS, history: int = 20) -> None:
        super().__init__()
        self.deploy = deploy
        op, os_, ap, as_ = dhav1w_mirror_maps(term_dims, history)
        self.register_buffer("obs_perm", op)
        self.register_buffer("obs_sign", os_)
        self.register_buffer("act_perm", ap)
        self.register_buffer("act_sign", as_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xm = x[:, self.obs_perm] * self.obs_sign
        out = self.deploy(torch.cat([x, xm], dim=0))
        a, am = out[: x.shape[0]], out[x.shape[0]:]
        return 0.5 * (a + am[:, self.act_perm] * self.act_sign)
