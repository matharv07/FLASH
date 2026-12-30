"""Run the stock sim2sim benchmark with live balance observations."""
from collections import deque

import mujoco
import numpy as np
import torch

import sim2sim_mujoco_dhav1w as sim
from xterra_loco.mjlab.rl.plan_a_model import DHAV1W_TERM_DIMS, PlanANet
from rsl_rl.modules import EmpiricalNormalization


def balance(model, data, root, wheels):
    mujoco.mj_subtreeVel(model, data)
    origin = data.xpos[root].copy()
    origin[2] = 0.
    com = data.subtree_com[root] - origin
    force, moment = np.zeros(3), np.zeros(3)
    wrench = np.zeros(6)
    for i, contact in enumerate(data.contact):
        a, b = contact.geom1, contact.geom2
        if (a in wheels) == (b in wheels) or contact.efc_address < 0:
            continue
        other = a if b in wheels else b
        if model.geom_bodyid[other] != 0:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        frame = contact.frame.reshape(3,3)
        sign = 1 if b in wheels else -1
        f = sign * (frame.T @ wrench[:3])
        force += f
        moment += sign * (frame.T @ wrench[3:]) + np.cross(contact.pos-origin, f)
    supported = force[2] > .05 * model.body_subtreemass[root] * 9.81
    yaw = np.arctan2(data.xmat[root,3], data.xmat[root,0])
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c,s],[-s,c]])
    zmp = rotation @ (np.array([-moment[1],moment[0]]) / force[2]) if supported else np.zeros(2)
    cmp = rotation @ (com[:2]-com[2]*force[:2]/force[2]) if supported else np.zeros(2)
    dcm = com + np.sqrt(.4/9.81)*data.subtree_linvel[root]
    dcm[:2] = rotation @ dcm[:2]
    return np.clip(np.r_[zmp,dcm,cmp,float(supported)],-3,3).astype(np.float32)


class BalanceActor:
    def __init__(self, checkpoint):
        state = checkpoint["actor_state_dict"]
        self.net = PlanANet(1360,16,(*DHAV1W_TERM_DIMS,8))
        self.net.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith("mlp.")})
        self.norm = EmpiricalNormalization(1360)
        self.norm.load_state_dict({k.split(".",1)[1]:v for k,v in state.items()
                                   if k.startswith("obs_normalizer.")})
        self.net.eval()
        self.norm.eval()
        self.action_std = state.get("distribution.std_param")
        self.history = deque(maxlen=20)
        self.previous_time = -1.

    def act_inference(self, observations):
        model, data = self.model, self.data
        point = balance(model,data,self.root,self.wheels)
        if not self.history or data.time < self.previous_time:
            self.history = deque([point]*20,maxlen=20)
        else:
            self.history.append(point)
        self.previous_time = data.time
        extra = torch.from_numpy(np.concatenate(self.history))[None]
        return self.net(self.norm(torch.cat((observations, extra),dim=-1)))


def load(path, **kwargs):
    return "mlp", BalanceActor(torch.load(path,map_location="cpu",weights_only=True)), 60, 20


def main():
    sim._build_torch_policy = load
    args = sim._build_parser().parse_args()
    context = sim.build_context(args)
    actor = context.torch_policy
    actor.model, actor.data = context.model, context.data
    actor.root = actor.model.body("base").id
    actor.wheels = {actor.model.geom(f"{leg}_wheel_collision").id
                    for leg in ("FL","FR","RL","RR")}
    sim._rollout(**vars(context))


if __name__ == "__main__":
    main()

