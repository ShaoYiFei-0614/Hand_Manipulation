# -*- coding: utf-8 -*-
"""数值梯度：对状态量做中心差分，逐项给出 d(term)/ds 与 d(R)/ds（R 已乘 step_coeff）。"""
import sys
import numpy as np
sys.path.insert(0, ".")
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv

CFGS = ["configs/cube_grasp.yaml"]


def build(cfgs):
    cfg = load_configs(cfgs)
    env = MujocoEnv(cfg, seed=0)
    env.reset()
    t = env.task
    t.compute_ctrl(np.zeros(t.act_dim))
    for k in range(1, 11):
        env.data.ctrl[t.act_ids] = t.ctrl_at(k, 10)
        import mujoco
        mujoco.mj_step(env.model, env.data)
    t._refresh_contacts()
    return env, t


def terms(env, t, mut):
    import mujoco
    qpos = env.data.qpos.copy()
    prev_tip = None if t._prev_tip_mean is None else t._prev_tip_mean.copy()
    max_h = t._max_h
    mut()
    mujoco.mj_forward(env.model, env.data)
    t._refresh_contacts()
    r, tm = t.compute_reward(np.zeros(t.act_dim), t.last_action, False)
    env.data.qpos[:] = qpos
    mujoco.mj_forward(env.model, env.data)
    t._refresh_contacts()
    t._prev_tip_mean = prev_tip
    t._max_h = max_h
    return r, tm


def grad(env, t, name, apply_delta, h):
    base_r, base = terms(env, t, lambda: None)
    _, up = terms(env, t, lambda: apply_delta(+h))
    _, dn = terms(env, t, lambda: apply_delta(-h))
    keys = set(base) | set(up) | set(dn)
    rows = []
    for k in keys:
        d = (up.get(k, 0.0) - dn.get(k, 0.0)) / (2 * h)
        if abs(d) > 1e-6:
            rows.append((k, d))
    dtot = (sum(up.values()) - sum(dn.values())) / (2 * h)
    rtot = (up.get("__r", 0.0) - dn.get("__r", 0.0)) / (2 * h)
    return base_r, dtot, rows


def main():
    cfgs = sys.argv[1:] or CFGS
    env, t = build(cfgs)
    qa = t.cube_qadr
    print("cfg:", " ".join(cfgs))
    print("cube", np.round(t.cube_pos(), 4), "wrist", np.round(t.body_pos("wrist"), 4))
    probes = [
        ("cube_z  (m)", lambda d: env.data.qpos.__setitem__(qa + 2, env.data.qpos[qa + 2] + d), 2e-3),
        ("cube_x  (m)", lambda d: env.data.qpos.__setitem__(qa + 0, env.data.qpos[qa + 0] + d), 1e-3),
        ("index_mcp_flex (rad)", lambda d: env.data.qpos.__setitem__(
            t.qpos_adr[t.joint_index("r_index_finger_mcp_flex")],
            env.data.qpos[t.qpos_adr[t.joint_index("r_index_finger_mcp_flex")]] + d), 0.05),
    ]
    for name, fn, h in probes:
        r0, dtot, rows = grad(env, t, name, fn, h)
        print("\n%-22s  base step reward %+.4f   dT/ds %+.3f   dR/ds(step_coeff) %+.3f"
              % (name, r0, dtot, dtot * t.step_coeff))
        for k, d in sorted(rows, key=lambda x: -abs(x[1])):
            print("    %-11s dT/ds %+9.3f   dR/ds %+9.4f" % (k, d, d * t.step_coeff))


main()
