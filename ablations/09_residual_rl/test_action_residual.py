"""Action-space residual (rl/residual.py) on both donors: v5 P2DMid m1800 and v9 A1 P2C m999.

    PYTHONPATH=. python -m pytest tests/test_action_residual.py -q
A donor's tests skip if its folder under baselines/ is absent.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from tensordict import TensorDict

from xterra_loco.mjlab.rl.action_filter import soft_bounds_from_deploy
from xterra_loco.mjlab.rl.plan_a_model import PlanAActorModel
from xterra_loco.mjlab.rl.plan_a_ppo import PlanAPPO
from xterra_loco.mjlab.rl.residual import PREFIX, WHEEL_INDICES, add_fresh_residual, ramp_value

REPO = Path(__file__).resolve().parents[1]
OBS = 1200
# donor folder, checkpoint, critic observation groups, forward-speed cap saved in the checkpoint
PROFILES = {
    "v5": ("baselines/v5_runA/checkpoints/best/P2DMid_m1800", "model_1800.pt", ("critic", "recon", "critic_v5"), 5.8),
    "v9": ("baselines/v9_A1_P2C/checkpoints/best/P2C_m999", "model_999.pt", ("critic", "recon"), 5.0),
}
DONOR, MODEL, GROUPS, SPEED_CAP = None, None, None, None      # set per profile by the fixture below
sys.path.insert(0, str(REPO / "scripts"))


@pytest.fixture(autouse=True, params=list(PROFILES))
def profile(request, monkeypatch):
    folder, model, critic_groups, cap = PROFILES[request.param]
    if not (REPO / folder / model).is_file():
        pytest.skip(f"{request.param} donor checkpoint absent")
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "DONOR", REPO / folder)
    monkeypatch.setattr(module, "MODEL", model)
    monkeypatch.setattr(module, "GROUPS", {"actor": ("actor",), "critic": critic_groups})
    monkeypatch.setattr(module, "SPEED_CAP", cap)
    return request.param


def _ckpt() -> dict:
    return torch.load(DONOR / MODEL, map_location="cpu", weights_only=False)


def _agent() -> dict:
    return yaml.unsafe_load((DONOR / "agent.yaml").read_text())


def _deploy() -> dict:
    return yaml.safe_load((DONOR / "deploy.yaml").read_text())


def _widths(sd: dict, critic_sd: dict) -> dict:
    recon = int(sd[sorted(k for k in sd if k.startswith("decoder.") and k.endswith("weight"))[-1]].shape[0])
    critic = int(critic_sd["obs_normalizer._mean"].shape[-1])
    priv = {"critic_v5": 9} if "critic_v5" in GROUPS["critic"] else {}
    return {"actor": OBS, "critic": critic - recon - sum(priv.values()), "recon": recon, **priv}


def _obs(n: int, scale: float = 1.0) -> TensorDict:
    ck = _ckpt()
    w = _widths(ck["actor_state_dict"], ck["critic_state_dict"])
    return TensorDict({k: torch.randn(n, d) * scale for k, d in w.items()}, batch_size=[n])


def _actor(residual: bool = True) -> PlanAActorModel:
    """The donor actor, with a fresh residual and the in-network filter and soft clip, as in training."""
    cfg = copy.deepcopy(_agent()["actor"])
    cfg.pop("class_name")
    cfg["action_residual"] = residual
    model = PlanAActorModel(_obs(2), {k: list(v) for k, v in GROUPS.items()}, "actor", 16, **cfg)
    sd = _ckpt()["actor_state_dict"]
    if residual:
        assert add_fresh_residual(sd, model)
    model.load_state_dict(sd, strict=True)
    model.action_filter.set_soft_bounds(*soft_bounds_from_deploy(_deploy()), 0.05)
    return model.eval()


def _randomise_residual(model: PlanAActorModel) -> None:
    """Non-zero weights: with the zero start, a code path that forgot the residual would still match."""
    with torch.no_grad():
        for p in model.mlp.residual.parameters():
            p.add_(torch.randn_like(p) * 0.3)


def _inputs(n: int = 64) -> torch.Tensor:
    """Raw observations near the donor's training distribution."""
    sd = _ckpt()["actor_state_dict"]
    torch.manual_seed(0)
    return sd["obs_normalizer._mean"] + torch.randn(n, OBS) * sd["obs_normalizer._std"]


def test_size_and_zero_start_equals_the_donor_final_pt():
    model = _actor()
    assert sum(p.numel() for p in model.mlp.residual.parameters()) == 71_824
    final = torch.jit.load(str(DONOR / "final.pt"), map_location="cpu").eval()
    x = _inputs()
    with torch.inference_mode():
        assert (model(TensorDict({"actor": x}, batch_size=[len(x)])) - final(x)).abs().max().item() < 1e-5


def test_correction_is_bounded_per_joint():
    model = _actor()
    res = model.mlp.residual
    with torch.no_grad():
        res.net[-1].bias.fill_(100.0)        # drive tanh to saturation
    out = res(torch.randn(8, 64), torch.randn(8, 60), torch.randn(8, 16))
    wheels = list(WHEEL_INDICES)
    legs = [i for i in range(16) if i not in wheels]
    assert out[:, legs].abs().max().item() == pytest.approx(0.2)
    assert out[:, wheels].abs().max().item() == pytest.approx(0.4)
    res.ramp.fill_(0.0)
    assert res(torch.randn(8, 64), torch.randn(8, 60), torch.randn(8, 16)).abs().max().item() == 0.0


def test_ramp_schedule():
    assert [ramp_value(i, 20, 100) for i in (0, 20, 70, 120, 299)] == [0.0, 0.0, 0.5, 1.0, 1.0]
    assert ramp_value(0, 0, 0) == 1.0


def test_export_and_sim2sim_match_training_with_a_nonzero_residual(tmp_path):
    import export_plan_a_final as ex
    from sim2sim_mujoco_dhav1w import _build_plan_a_policy

    model = _actor()
    _randomise_residual(model)
    model.mlp.residual.ramp.fill_(0.7)       # a checkpoint saved mid-ramp must export the same way
    ckpt = {"actor_state_dict": model.state_dict(), "iter": 0}
    acfg = dict(_agent()["actor"], action_residual=True)
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "agent.yaml").write_text(yaml.dump({"actor": acfg}))

    x = _inputs()
    with torch.inference_mode():
        want = model(TensorDict({"actor": x}, batch_size=[len(x)]))
        base_only = torch.jit.load(str(DONOR / "final.pt"), map_location="cpu")(x)
    assert (want - base_only).abs().max().item() > 1e-2     # the residual really changes the action

    ts = torch.jit.script(ex.build(ckpt, acfg, _deploy()))
    with torch.inference_mode():
        assert (ts(x) - want).abs().max().item() < 1e-5
        assert (model.as_jit()(x) - want).abs().max().item() < 1e-5
        sim = _build_plan_a_policy(str(tmp_path / "model_0.pt"), ckpt, _deploy())[1]
        assert (sim(x) - want).abs().max().item() < 1e-5

    with pytest.raises(ValueError):          # a residual checkpoint must not load as a plain policy
        ex.build(ckpt, dict(acfg, action_residual=False), _deploy())


def test_mirror_loss_includes_the_residual():
    model = _actor()
    x = _inputs()
    before = model.mirror_loss(x).item()
    _randomise_residual(model)
    loss = model.mirror_loss(x)
    assert abs(loss.item() - before) > 1e-6
    loss.backward()
    assert sum(p.grad.abs().sum().item() for p in model.mlp.residual.parameters()) > 0.0


def test_warm_start_adds_only_the_residual():
    model = _actor()
    sd = _ckpt()["actor_state_dict"]
    donor_keys = set(sd)
    assert add_fresh_residual(sd, model)
    assert set(sd) - donor_keys == {PREFIX + k for k in model.mlp.residual.state_dict()}
    assert not add_fresh_residual(sd, model)             # already there: left as it is
    sd.pop("mlp.gate.0.weight")
    with pytest.raises(RuntimeError):                    # every other tensor is still checked
        model.load_state_dict(sd, strict=True)


def _ppo(monkeypatch, env: dict, residual: bool = True) -> PlanAPPO:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    agent = _agent()
    cfg = copy.deepcopy({k: agent[k] for k in ("actor", "critic", "algorithm")})
    for model_cfg in (cfg["actor"], cfg["critic"]):
        for key in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            model_cfg.pop(key, None)              # mjlab's runner strips these unused fields before construction
    cfg.update(obs_groups={k: list(v) for k, v in GROUPS.items()}, num_steps_per_env=4, multi_gpu=None)
    cfg["actor"]["action_residual"] = residual
    n = 32
    alg = PlanAPPO.construct_algorithm(_obs(n), SimpleNamespace(num_envs=n, num_actions=16), cfg, "cpu")
    ck = _ckpt()
    sd = ck["actor_state_dict"]
    if residual:
        add_fresh_residual(sd, alg.actor)
    alg.actor.load_state_dict(sd, strict=True)
    alg.critic.load_state_dict(ck["critic_state_dict"], strict=True)
    return alg


def _iterate(alg: PlanAPPO) -> dict:
    n = alg.storage.num_envs
    alg.train_mode()
    with torch.inference_mode():
        for _ in range(alg.storage.num_transitions_per_env):
            obs = _obs(n)
            alg.act(obs)
            alg.process_env_step(obs, torch.randn(n), torch.zeros(n), {})
        alg.compute_returns(_obs(n))
    return alg.update()


def _changed(before: dict, module: torch.nn.Module) -> set[str]:
    return {k for k, v in module.state_dict().items() if not torch.equal(v, before[k])}


def test_ppo_trains_only_residual_std_and_critic_after_the_burn_in(monkeypatch):
    torch.manual_seed(0)
    alg = _ppo(monkeypatch, {
        "XT_TRAINABLE": "residual", "XT_SYM_AUG": "1", "XT_MIRROR_COEF": "0.1",
        "XT_CRITIC_WARMUP_MIN_ITERS": "1", "XT_CRITIC_WARMUP_MAX_ITERS": "1",
        "XT_RESIDUAL_RAMP_START": "1", "XT_RESIDUAL_RAMP_ITERS": "2",
        "XT_LR": "3e-4", "XT_LR_END": "1e-4", "XT_LR_DECAY_ITERS": "3",
    })
    actor0 = copy.deepcopy(alg.actor.state_dict())
    critic0 = copy.deepcopy(alg.critic.state_dict())

    out = _iterate(alg)                                  # burn-in: the actor must not move
    assert not {k for k in _changed(actor0, alg.actor) if not k.startswith(("recon_normalizer", PREFIX + "ramp"))}
    assert _changed(critic0, alg.critic)
    assert out["residual_ramp"] == 0.0 and alg.learning_rate == pytest.approx(3e-4)

    ramps, rates = [], []
    for _ in range(2):
        out = _iterate(alg)
        ramps.append(out["residual_ramp"])
        rates.append(alg.learning_rate)
    assert ramps == [0.0, 0.5]
    assert rates == [pytest.approx(2e-4), pytest.approx(1e-4)]

    moved = {k for k in _changed(actor0, alg.actor) if not k.startswith("recon_normalizer")}
    allowed = {PREFIX + k for k in alg.actor.mlp.residual.state_dict()} | {"distribution.std_param"}
    assert moved and moved <= allowed, moved - allowed   # base, normaliser and decoders untouched
    assert any(k.startswith(PREFIX + "net.") for k in moved)


def test_mean_action_handed_to_the_env_includes_the_residual(monkeypatch):
    """v6+ smoothness / torque-slew rewards price ``env._xt_act_mean``: it must be base plus residual, at this ramp."""
    torch.manual_seed(0)
    alg = _ppo(monkeypatch, {"XT_TRAINABLE": "residual", "XT_RESIDUAL_RAMP_ITERS": "0"})
    _randomise_residual(alg.actor)
    obs = _obs(alg.storage.num_envs)
    alg.eval_mode()
    with torch.inference_mode():
        alg.act(obs)
        want = alg.actor(obs)
        assert (alg._env_ref._xt_act_mean - want).abs().max().item() < 1e-5
        alg.actor.mlp.residual.ramp.fill_(0.0)
        assert (alg.actor(obs) - want).abs().max().item() > 1e-2


def test_finetune_control_trains_the_base_but_keeps_the_normaliser(monkeypatch):
    torch.manual_seed(0)
    alg = _ppo(monkeypatch, {"XT_FREEZE_ACTOR_NORM": "1", "XT_LR": "3e-4", "XT_LR_END": "1e-4"}, residual=False)
    before = copy.deepcopy(alg.actor.state_dict())
    out = _iterate(alg)
    moved = _changed(before, alg.actor)
    assert "mlp.encoder.0.weight" in moved
    assert not any(k.startswith("obs_normalizer") for k in moved)
    assert "residual_ramp" not in out and alg.schedule == "fixed"


def test_warm_start_restores_only_the_speed_cap():
    from xterra_loco.mjlab.rl.runner import XTerraOnPolicyRunner

    env = SimpleNamespace(common_step_counter=0)
    XTerraOnPolicyRunner._restore_speed_cap(SimpleNamespace(env=env), str(DONOR / MODEL))
    assert env._xt_speed_cap == pytest.approx(SPEED_CAP)
    assert env._xt_speed_cnt == env._xt_speedst_cnt == 0.0
    assert not hasattr(env, "_xt_speed_last_it") and env.common_step_counter == 0


def test_frozen_critic_and_ramp_off_when_continuing_a_residual(monkeypatch):
    torch.manual_seed(0)
    env = {"XT_TRAINABLE": "residual", "XT_FREEZE_CRITIC": "1", "XT_RESIDUAL_RAMP_ITERS": "0"}
    alg = _ppo(monkeypatch, env)
    actor0 = copy.deepcopy(alg.actor.state_dict())
    critic0 = copy.deepcopy(alg.critic.state_dict())
    out = _iterate(alg)
    assert not _changed(critic0, alg.critic)                     # weights and input statistics
    assert out["residual_ramp"] == 1.0 and out["value"] > 0.0    # full correction; value loss still reported
    assert any(k.startswith(PREFIX + "net.") for k in _changed(actor0, alg.actor))

    monkeypatch.setenv("XT_CRITIC_WARMUP_MIN_ITERS", "5")
    with pytest.raises(ValueError):
        _ppo(monkeypatch, env)
