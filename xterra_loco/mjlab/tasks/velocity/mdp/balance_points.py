"""Centroidal observations on a horizontal support plane (ported unchanged from branch sarwesh, S. Barnwal: docs/STABILITY_EXPERIMENTS_COMPILATION.md 2).
Used by XT_BAL_CRITIC=1 as a critic-only group (config/dhav1w/v9_env_cfg.add_balance_critic): the actor never sees it."""
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse


def balance_points(env):
    robot = env.scene["robot"]
    data = robot.data
    masses = data.model.body_mass[:, data.indexing.body_ids].unsqueeze(-1)
    total_mass = masses.sum(dim=1)
    com = (masses * data.body_com_pos_w).sum(dim=1) / total_mass
    velocity = (masses * data.body_com_lin_vel_w).sum(dim=1) / total_mass

    # Local horizontal coordinates, with the reference plane at the flat floor.
    origin = data.root_link_pos_w.clone()
    origin[:, 2] = env.scene.env_origins[:, 2]
    c = com - origin
    wrench = env.scene["wheels_ground_contact"].data
    # Contact sensor reports the wrench exerted by the primary on the terrain.
    force = -wrench.force.sum(dim=1)
    moment = -(wrench.torque + torch.linalg.cross(wrench.pos - origin[:, None], wrench.force)).sum(dim=1)
    fz = force[:, 2:3]
    supported = fz > .05 * total_mass * 9.81
    denominator = fz.clamp_min(1.)
    zmp = torch.stack((-moment[:, 1], moment[:, 0]), dim=1) / denominator
    cmp = c[:, :2] - c[:, 2:3] * force[:, :2] / denominator
    dcm = c + (0.4 / 9.81)**0.5 * velocity

    # Rotate by yaw only. Vertical DCM remains relative to the support plane.
    q = data.root_link_quat_w
    w, x, y, z = q.unbind(dim=-1)
    half_yaw = .5 * torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    zero = torch.zeros_like(half_yaw)
    heading = torch.stack((half_yaw.cos(), zero, zero, half_yaw.sin()), dim=1)

    def horizontal(point):
        xyz = torch.cat((point, zero[:, None]), dim=1)
        xy = quat_apply_inverse(heading, xyz)[:, :2]
        return torch.where(supported, xy, 0.)

    return torch.cat((horizontal(zmp), quat_apply_inverse(heading, dcm),
                      horizontal(cmp), supported.float()), dim=1).nan_to_num().clamp(-3., 3.)


def balance_metric(env, name):
    if name == "forward_speed":
        return env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    values = balance_points(env)
    if name == "support":
        return values[:, 7]
    component = {"zmp": slice(0, 2), "dcm": slice(2, 5), "cmp": slice(5, 7)}[name]
    return torch.linalg.vector_norm(values[:, component], dim=1)

