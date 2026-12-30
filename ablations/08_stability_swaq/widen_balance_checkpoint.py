"""Widen Vishesh's P2-E actor and verify its initial actions and gradients."""
from pathlib import Path
import torch
from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS, PlanANet

src = Path("stride_5.9ms_submission/final_weights.pt")
dst = Path("logs/him_rsl_rl/balance_plan_b/p2e_zero_balance_seed.pt")
checkpoint = torch.load(src, map_location="cpu", weights_only=True)
old = checkpoint["actor_state_dict"]
new = dict(old)
for key, value in old.items():
    if key == "mlp.encoder.0.weight":
        extra = 160
    elif key == "mlp.gate.0.weight" or (
        key.startswith("mlp.experts.") and key.endswith(".0.weight")
    ):
        extra = 8
    elif key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        extra = 160
    else:
        continue
    fill = 1 if key.endswith(("._var", "._std")) else 0
    new[key] = torch.cat((value, value.new_full((*value.shape[:-1], extra), fill)), dim=-1)

torch.manual_seed(42)
original = PlanANet(1200, 16, DHAV1W_TERM_DIMS)
widened = PlanANet(1360, 16, (*DHAV1W_TERM_DIMS, 8))
for net, state in ((original, old), (widened, new)):
    net.load_state_dict({k.removeprefix("mlp."): v for k,v in state.items() if k.startswith("mlp.")})
x = torch.randn(256, 1360)
a = original(x[:, :1200])
b = widened(x)
torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
b.square().mean().backward()
layers = [widened.encoder[0], widened.gate[0], *(e[0] for e in widened.experts)]
assert all(torch.count_nonzero(layer.weight.grad[:, -8:]) > 0 for layer in layers)
print("Max mean-action difference:", (a-b).abs().max().item(), flush=True)
print("All five widened layers received nonzero gradients on new columns.", flush=True)
dst.parent.mkdir(parents=True, exist_ok=True)
torch.save(dict(actor_state_dict=new, critic_state_dict=checkpoint["critic_state_dict"],
                iter=0, infos={}), dst)
print(dst)
