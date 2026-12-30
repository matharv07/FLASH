#!/usr/bin/env python3
"""Offline encoder study: SWAQ (next-step privileged prediction) vs the teacher-student latent alignment of
Shi et al., Procedia Computer Science 271 (2025) 23-29 ("integrated latent encoding"). Both from scratch, same data,
same encoder (our deployed 1200 -> 512 -> 256 -> 64), same steps / batch / optimiser, several seeds.

Arms
  swaq   history encoder S -> latent -> decoder -> next-step 115 privileged values.
  paper  teacher encoder T(privileged_t) -> latent_T. Decoder first reads latent_T only; from 20 % of training the
         alignment loss ||latent_S - sg(latent_T)||^2 is on, and the decoder input switches per sample from latent_T to
         latent_S with probability rising linearly 0 -> 1 between 20 % and 70 % of training. Same decoder target as swaq,
         so only the route of the information differs. (The paper's teacher latent is shaped by RL; offline it is shaped
         by the next-step target instead: see the limits printed at the end.)
  combo  extra: swaq + the paper's alignment term (decoder always on latent_S; teacher trained by its own decoder pass).
  cts    offline analogue of CTS (arXiv 2405.10830), see the comment in train_arm (run with --arms cts).
Status 2026-11-27: swaq 5/5 seeds, paper 5/5, cts 2/5, combo not run (study stopped).
KNOWN BUG: "noise sensitivity" is invalid for the recorded-policy and teacher rows (the noise never reaches their input).
Reference rows (no training of their own here): random untrained encoder; the recorded policy's own encoder.

Scores on held-out envs (the last 20 % of env ids): next-step prediction R^2 per group; linear-probe R^2 from the
latent to current physical quantities (velocity, payload, centre of mass, friction, terrain under the wheels,
contacts, motor strength / no-load speed / kp); how well [latent, newest frame] predicts the policy's action; latent
sensitivity to 5 % input noise.

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/encoder_study/train_eval.py --steps 15000 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
DEV = "cuda:0"


def mlp(i, hidden, o):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class UnitNorm(nn.Module):
    """L2-normalise the latent onto the unit hypersphere (CTS)."""

    def forward(self, x):
        return nn.functional.normalize(x, dim=-1)


def ridge_r2(xtr, ytr, xte, yte, alpha=1e-2):
    """Per-target R^2 of a ridge regression (standardised inputs, intercept)."""
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    a, b = (xtr - mu) / sd, (xte - mu) / sd
    a = torch.cat([a, torch.ones(len(a), 1, device=a.device)], 1)
    b = torch.cat([b, torch.ones(len(b), 1, device=b.device)], 1)
    w = torch.linalg.solve(a.T @ a + alpha * len(a) * torch.eye(a.shape[1], device=a.device), a.T @ ytr)
    pred = b @ w
    var = yte.var(0)
    r2 = 1 - ((pred - yte) ** 2).mean(0) / var.clamp(min=1e-12)
    return torch.where(var > 1e-10, r2, torch.full_like(r2, float("nan")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "logs/encoder_study/data.npz"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=["swaq", "paper", "combo"])
    ap.add_argument("--align", type=float, default=1.0)
    ap.add_argument("--out", default=str(REPO / "logs/encoder_study/results.json"))
    a = ap.parse_args()

    t0 = time.time()
    D = np.load(a.data)
    meta = json.loads(str(D["meta"]))
    T, N = D["done"].shape
    n_te = N // 5
    tr_env, te_env = np.arange(N - n_te), np.arange(N - n_te, N)
    actor = torch.from_numpy(D["actor"]).to(DEV)                       # fp16 [T, N, 1200]
    recon = torch.from_numpy(D["recon"]).to(DEV)
    critic = torch.from_numpy(D["critic"]).to(DEV)
    motor = torch.from_numpy(D["motor"]).to(DEV)
    mu_pol = torch.from_numpy(D["mu"]).to(DEV)
    done = torch.from_numpy(D["done"]).to(DEV)
    priv = torch.cat([recon, critic, motor], -1)                       # teacher input at t (incl. last action)
    print(f"[data] T={T} N={N} actor {tuple(actor.shape)} priv {priv.shape[-1]}  ({time.time() - t0:.0f} s)", flush=True)

    # valid (t, n) pairs with a next step in the same episode
    tt, nn_ = torch.meshgrid(torch.arange(T - 1, device=DEV), torch.arange(N, device=DEV), indexing="ij")
    ok = ~done[:-1]
    is_te = torch.zeros(N, dtype=torch.bool, device=DEV)
    is_te[torch.as_tensor(te_env, device=DEV)] = True
    pairs = {s: (tt[ok & (is_te[nn_] if s == "te" else ~is_te[nn_])], nn_[ok & (is_te[nn_] if s == "te" else ~is_te[nn_])])
             for s in ("tr", "te")}
    print(f"[data] pairs train {len(pairs['tr'][0])}, test {len(pairs['te'][0])}", flush=True)

    def stats(x):
        f = x[pairs["tr"]].float()
        return f.mean(0), f.std(0) + 1e-2

    ax_m, ax_s = stats(actor)
    pv_m, pv_s = stats(priv)
    rc = recon[1:][pairs["tr"]]                                          # next-step targets (train)
    y_m, y_s = rc.mean(0), rc.std(0) + 1e-2

    def batch(split, idx):
        t, n = pairs[split][0][idx], pairs[split][1][idx]
        x = (actor[t, n].float() - ax_m) / ax_s
        p = (priv[t, n] - pv_m) / pv_s
        y = (recon[t + 1, n] - y_m) / y_s
        return x, p, y

    # recon term slices
    names = meta["names"]["recon"]
    dims = [d[0] for d in meta["dims"]["recon"]]
    off = np.cumsum([0] + dims)
    sl = {n: slice(int(off[i]), int(off[i + 1])) for i, n in enumerate(names)}
    priv_groups = ["base_lin_vel", "wheel_contact", "wheel_terrain", "payload", "wheel_friction"]
    own_groups = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"]

    def train_arm(arm, seed):
        torch.manual_seed(seed)
        enc = mlp(1200, (512, 256), 64).to(DEV)
        dec = mlp(64, (128, 128), 115).to(DEV)
        mods = [enc, dec]
        tea = None
        if arm in ("paper", "combo"):
            tea = mlp(priv.shape[-1], (256, 128), 64).to(DEV)
            mods.append(tea)
        if arm == "cts":      # CTS (arXiv 2405.10830): 512-256 encoders, unit-norm latents (64 here, 32 in the paper)
            tea = nn.Sequential(mlp(priv.shape[-1], (512, 256), 64), UnitNorm()).to(DEV)
            enc = nn.Sequential(enc, UnitNorm())
            mods = [enc, dec, tea]
        opt = torch.optim.Adam([p for m in mods for p in m.parameters()], lr=a.lr)
        ntr = len(pairs["tr"][0])
        curve = []
        for step in range(a.steps + 1):
            frac = step / a.steps
            if step % 1000 == 0 or step == a.steps:
                curve.append((step, evaluate_pred(enc, dec)))
            if step == a.steps:
                break
            idx = torch.randint(ntr, (a.batch,), device=DEV)
            x, p, y = batch("tr", idx)
            lS = enc(x)
            if arm == "swaq":
                loss = (dec(lS) - y).pow(2).mean()
            elif arm == "paper":
                lT = tea(p)
                pS = min(max((frac - 0.2) / 0.5, 0.0), 1.0)
                use_s = (torch.rand(len(x), 1, device=DEV) < pS).float()
                lat = use_s * lS + (1 - use_s) * lT
                loss = (dec(lat) - y).pow(2).mean()
                if frac >= 0.2:
                    loss = loss + a.align * (lS - lT.detach()).pow(2).mean()
            elif arm == "cts":
                # 3 : 1 teacher : student groups from the start. The decoder (offline stand-in for the policy) reads latent_T
                # for the teacher group and latent_S for the student group; the task loss trains teacher + decoder only. The
                # student encoder is trained ONLY by matching latent_T (same robot, same step) on the student group. Groups
                # are drawn per sample, so the student still sees all of the fixed data set.
                lT = tea(p)
                stu = torch.rand(len(x), device=DEV) < 0.25
                lat = torch.where(stu[:, None], lS.detach(), lT)
                loss = (dec(lat) - y).pow(2).mean() + ((lS - lT.detach()).pow(2).sum(-1) * stu).sum() / stu.sum().clamp(min=1)
            else:  # combo
                lT = tea(p)
                loss = (dec(lS) - y).pow(2).mean() + (dec(lT) - y).pow(2).mean() + a.align * (lS - lT.detach()).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return enc, dec, tea, curve

    @torch.no_grad()
    def evaluate_pred(enc, dec, use_teacher=None):
        """Next-step R^2 (normalised targets) on test pairs, per recon group."""
        nte = len(pairs["te"][0])
        se = torch.zeros(115, device=DEV)
        s1 = torch.zeros(115, device=DEV)
        s2 = torch.zeros(115, device=DEV)
        for i in range(0, nte, 32768):
            idx = torch.arange(i, min(i + 32768, nte), device=DEV)
            x, p, y = batch("te", idx)
            pred = dec(use_teacher(p) if use_teacher is not None else enc(x))
            se += ((pred - y) ** 2).sum(0)
            s1 += y.sum(0)
            s2 += (y ** 2).sum(0)
        var = s2 / nte - (s1 / nte) ** 2
        r2 = 1 - (se / nte) / var.clamp(min=1e-8)
        out = {}
        for g in priv_groups + own_groups:
            v = r2[sl[g]]
            v = v[var[sl[g]] > 1e-6]
            out[g] = float(v.mean()) if len(v) else float("nan")
        out["privileged_mean"] = float(np.nanmean([out[g] for g in priv_groups]))
        out["own_state_mean"] = float(np.nanmean([out[g] for g in own_groups]))
        return out

    # probe targets: current physical quantities
    def probe_targets(t, n):
        r, m = recon[t, n], motor[t, n]
        return {
            "velocity": r[:, sl["base_lin_vel"]],
            "payload mass": r[:, sl["payload"]][:, :1],
            "centre of mass": r[:, sl["payload"]][:, 2:5],
            "friction": r[:, sl["wheel_friction"]],
            "terrain under wheels": r[:, sl["wheel_terrain"]],
            "wheel contact": r[:, sl["wheel_contact"]],
            "leg strength": torch.cat([m[:, 16:24], m[:, 40:44]], 1),
            "leg no-load speed": torch.cat([m[:, 24:32], m[:, 44:48]], 1),
            "leg kp": torch.cat([m[:, 0:8], m[:, 32:36]], 1),
            "hardware motor flag": m[:, 64:65],
        }

    g = torch.Generator(device="cpu").manual_seed(123)
    ptr = torch.randperm(len(pairs["tr"][0]), generator=g)[:120000].to(DEV)
    pte = torch.randperm(len(pairs["te"][0]), generator=g)[:60000].to(DEV)
    Ptr = (pairs["tr"][0][ptr], pairs["tr"][1][ptr])
    Pte = (pairs["te"][0][pte], pairs["te"][1][pte])
    Ytr, Yte = probe_targets(*Ptr), probe_targets(*Pte)

    def frames(t, n):
        x = (actor[t, n].float() - ax_m) / ax_s
        return x

    from xterra_loco.mjlab.rl.plan_a_model import term_major_frame_index
    fidx = term_major_frame_index((3, 3, 3, 16, 16, 16, 3), 20).view(20, 60)[-1].to(DEV)

    @torch.no_grad()
    def latent_scores(lat_fn):
        xtr, xte = frames(*Ptr), frames(*Pte)
        ltr = torch.cat([lat_fn(xtr[i:i + 32768], Ptr[0][i:i + 32768], Ptr[1][i:i + 32768]) for i in range(0, len(xtr), 32768)])
        lte = torch.cat([lat_fn(xte[i:i + 32768], Pte[0][i:i + 32768], Pte[1][i:i + 32768]) for i in range(0, len(xte), 32768)])
        out = {}
        for k in Ytr:
            out[k] = float(torch.nanmean(ridge_r2(ltr, Ytr[k], lte, Yte[k])))
        mtr, mte = mu_pol[Ptr], mu_pol[Pte]
        out["policy action (latent + newest frame)"] = float(torch.nanmean(
            ridge_r2(torch.cat([ltr, xtr[:, fidx]], 1), mtr, torch.cat([lte, xte[:, fidx]], 1), mte)))
        eps = 0.05 * torch.randn_like(xte)
        ln = torch.cat([lat_fn(xte[i:i + 32768] + eps[i:i + 32768], Pte[0][i:i + 32768], Pte[1][i:i + 32768])
                        for i in range(0, len(xte), 32768)])
        out["noise sensitivity"] = float((ln - lte).norm(dim=1).mean() / (lte - lte.mean(0)).norm(dim=1).mean())
        return out

    results = {"meta": {"T": T, "N": N, "steps": a.steps, "batch": a.batch, "lr": a.lr, "align": a.align,
                        "train_pairs": len(pairs["tr"][0]), "test_pairs": len(pairs["te"][0])}, "runs": []}

    # reference rows
    with torch.no_grad():
        xtr_ = frames(*Ptr)
        out = {k: float(torch.nanmean(ridge_r2(xtr_[:, fidx], Ytr[k], frames(*Pte)[:, fidx], Yte[k]))) for k in Ytr}
        out["policy action (latent + newest frame)"] = float(torch.nanmean(
            ridge_r2(xtr_[:, fidx], mu_pol[Ptr], frames(*Pte)[:, fidx], mu_pol[Pte])))
        results["runs"].append({"arm": "newest frame only (no latent)", "seed": -1, "probe": out})
    torch.manual_seed(99)
    rnd = mlp(1200, (512, 256), 64).to(DEV)
    results["runs"].append({"arm": "random untrained encoder", "seed": -1, "probe": latent_scores(lambda x, t, n: rnd(x))})
    from xterra_loco.mjlab.rl.plan_a_model import load_frozen_plan_a
    pol = load_frozen_plan_a(meta["policy"], DEV)
    results["runs"].append({"arm": "recorded policy's own encoder (RL + SWAQ)", "seed": -1,
                            "probe": latent_scores(lambda x, t, n: pol[1].encode(pol[0](actor[t, n].float()))[0])})
    print("[ref] done", flush=True)

    for arm in a.arms:
        for seed in a.seeds:
            ts = time.time()
            enc, dec, tea, curve = train_arm(arm, seed)
            enc.eval(), dec.eval()
            row = {"arm": arm, "seed": seed, "pred": curve[-1][1], "curve": curve,
                   "probe": latent_scores(lambda x, t, n: enc(x))}
            if tea is not None:
                tea.eval()
                row["teacher_pred"] = evaluate_pred(enc, dec, use_teacher=tea)
                row["teacher_probe"] = latent_scores(lambda x, t, n: tea((priv[t, n] - pv_m) / pv_s))
                with torch.no_grad():
                    xs, ps, _ = batch("te", torch.arange(min(60000, len(pairs["te"][0])), device=DEV))
                    lt, ls = tea(ps), enc(xs)
                    row["align_rel_err"] = float((ls - lt).norm(dim=1).mean() / (lt - lt.mean(0)).norm(dim=1).mean())
            results["runs"].append(row)
            print(f"[{arm} seed {seed}] {time.time() - ts:.0f} s  next-step privileged R2 {row['pred']['privileged_mean']:.3f} "
                  f"own {row['pred']['own_state_mean']:.3f}", flush=True)
            Path(a.out).write_text(json.dumps(results, indent=1))
    print("[done]", a.out, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
