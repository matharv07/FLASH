"""E3: Butterworth action filter after the Plan A actor (rl/action_filter.py).

    PYTHONPATH=. python -m pytest tests/test_action_filter.py -q
The checkpoint tests use the P2-D model_1400 donor (donors/p2d_model_1400.pt) and skip if it is absent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import yaml
from tensordict import TensorDict

from xterra_loco.mjlab.rl.action_filter import ActionFiltered, ButterworthActionFilter, butterworth_coeffs, gain
from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS, PlanAActorModel

REPO = Path(__file__).resolve().parents[1]
DONOR = REPO / "donors/p2d_model_1400.pt"
AGENT = REPO / "donors/p2d_agent.yaml"
DT, H, F = 0.02, 20, sum(DHAV1W_TERM_DIMS)


def test_identity_when_off():
    assert butterworth_coeffs(0.0, DT) == (1.0, 0.0, 0.0)
    f = ButterworthActionFilter(0.0, DT, DHAV1W_TERM_DIMS, H)
    mu, x = torch.randn(4, 16), torch.randn(4, H * F)
    assert torch.equal(f(mu, x), mu)


def test_unit_dc_gain_and_low_pass_shape():
    b0, a1, a2 = butterworth_coeffs(10.0, DT)
    assert b0 + 0.0 == pytest.approx(1.0 + a1 + a2)
    assert gain(10.0, DT, 0.0) == pytest.approx(1.0)
    g = [gain(10.0, DT, f) for f in (3.5, 8.0, 12.0, 20.0, 25.0)]
    assert g[0] > 0.9                       # the ~3.5 Hz stride passes
    assert all(a > b for a, b in zip(g, g[1:]))   # monotonic roll-off
    assert g[-1] < 0.6                      # jitter near Nyquist is cut
    with pytest.raises(ValueError):
        butterworth_coeffs(30.0, DT)


def test_step_response_settles_to_the_command():
    f = ButterworthActionFilter(10.0, DT, DHAV1W_TERM_DIMS, H)
    y1 = y2 = torch.zeros(1, 16)
    x = torch.ones(1, 16)
    for _ in range(60):
        y = f.b0 * x - f.a1 * y1 - f.a2 * y2
        y2, y1 = y1, y
    assert torch.allclose(y1, x, atol=1e-4)


def test_reads_the_two_newest_last_action_frames():
    f = ButterworthActionFilter(10.0, DT, DHAV1W_TERM_DIMS, H)
    x = torch.zeros(1, H * F)
    start = H * sum(DHAV1W_TERM_DIMS[:5])
    for k in range(H):                     # frame k of last_action = constant k (oldest 0 ... newest 19)
        x[0, start + k * 16:start + (k + 1) * 16] = float(k)
    out = f(torch.zeros(1, 16), x)
    expect = -f.a1 * 19.0 - f.a2 * 18.0
    assert torch.allclose(out, torch.full((1, 16), expect))


def _donor():
    if not DONOR.exists() or not AGENT.exists():
        pytest.skip("donor checkpoint not in the repo")
    ckpt = torch.load(DONOR, map_location="cpu", weights_only=False)
    acfg = dict(yaml.unsafe_load(AGENT.read_text())["actor"])
    return ckpt, acfg


def test_warm_start_loads_strict_with_filter_on():
    ckpt, acfg = _donor()
    sd = ckpt["actor_state_dict"]
    recon = int(sd["decoder.mlp.0.weight"].shape[1]) if "decoder.mlp.0.weight" in sd else None
    obs = {"actor": torch.zeros(2, H * F)}
    if any(k.startswith("decoder.") for k in sd):
        out_key = sorted(k for k in sd if k.startswith("decoder.") and k.endswith("weight"))[-1]
        obs["recon"] = torch.zeros(2, int(sd[out_key].shape[0]))
    del recon
    kw = {k: v for k, v in acfg.items() if k not in ("class_name",)}
    kw.update(action_filter_hz=10.0)
    model = PlanAActorModel(TensorDict(obs, batch_size=[2]), {"actor": ["actor"]}, "actor", 16, **kw)
    model.load_state_dict(sd, strict=True)
    td = TensorDict({"actor": torch.randn(2, H * F)}, batch_size=[2])
    mu = model(td)
    assert mu.shape == (2, 16) and torch.isfinite(mu).all()


def test_export_includes_the_filter():
    ckpt, acfg = _donor()
    sys.path.insert(0, str(REPO / "scripts"))
    import export_plan_a_final as ex
    acfg["action_filter_hz"] = 10.0
    deploy = ex.build_deploy(ckpt, acfg)
    assert isinstance(deploy, ActionFiltered)
    ts = torch.jit.script(deploy)
    x = torch.randn(8, H * F) * 2.0
    with torch.inference_mode():
        plain = deploy.inner(x)
        f = deploy.action_filter
        manual = f.b0 * plain - f.a1 * x[:, f.i1:f.i1 + 16] - f.a2 * x[:, f.i2:f.i2 + 16]
        assert (ts(x) - manual).abs().max().item() < 1e-5
    acfg["action_filter_hz"] = 0.0
    assert not isinstance(ex.build_deploy(ckpt, acfg), ActionFiltered)
