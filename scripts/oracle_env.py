# -*- coding: utf-8 -*-
"""用**环境自己的动作接口**复现脚本抓取。

前面的 oracle 都是直接写 ctrl。这里改成每步把"想要的关节目标"换算成动作
a = (target - q) / action_scale，走 env.step()。若这样也能把方块抬起来，
就说明动作通道（0.05 rad/步、EMA、插值）完全够用，学不会不是动作幅度的问题。
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv

cfg = load_configs(["configs/cube_grasp.yaml"])
env = MujocoEnv(cfg, seed=7)
obs, _ = env.reset()
t = env.task
m, d = env.model, env.data
wrist = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r_wrist_imu_frame")
assert wrist >= 0
arm = list(t.act_ids[:6]); hand = list(t.act_ids[6:])
arm_qadr = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in arm]
arm_dofs = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in arm]
lo = m.actuator_ctrlrange[arm, 0]; hi = m.actuator_ctrlrange[arm, 1]
hlo, hhi = m.actuator_ctrlrange[hand, 0], m.actuator_ctrlrange[hand, 1]
scale = t.action_scale
c0 = t.cube_pos().copy()
home_hand = np.array([d.ctrl[a] for a in hand])


def ik(p_target, q_init, iters=250, step=0.5):
    qpos = d.qpos.copy(); qvel = d.qvel.copy()
    q = q_init.copy()
    try:
        for _ in range(iters):
            for a, v in zip(arm_qadr, q):
                d.qpos[a] = v
            mujoco.mj_forward(m, d)
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, wrist)
            err = np.asarray(p_target) - d.site_xpos[wrist]
            if np.linalg.norm(err) < 5e-4:
                break
            q = np.clip(q + np.linalg.pinv(jp[:, arm_dofs]) @ (step * err), lo, hi)
    finally:
        d.qpos[:] = qpos; d.qvel[:] = qvel; mujoco.mj_forward(m, d)
    return q


def act_to(arm_t, hand_t, n):
    for _ in range(n):
        q = t.joint_pos()
        a = np.zeros(26)
        a[:6] = (np.asarray(arm_t) - q[:6]) / scale
        a[6:] = (np.asarray(hand_t) - q[6:]) / scale
        obs, r, done, trunc, info = env.step(a)
        yield float(t.cube_pos()[2]) - c0[2], r, done, trunc


def set_hand(f):
    h = home_hand.copy(); h[0::4] += f; h[2::4] += f; h[3::4] += f * 0.7
    return np.clip(h, hlo, hhi)


q_arm = t.joint_pos()[:6].copy()
q_arm = ik([c0[0], c0[1], c0[2] + 0.12], q_arm)
for _ in act_to(q_arm, home_hand, 40):
    pass
q_arm = ik([c0[0], c0[1], c0[2] + 0.09], q_arm)
for _ in act_to(q_arm, home_hand, 40):
    pass
print("descend: cube_z=%.4f tips=%d" % (t.cube_pos()[2] - c0[2], int(t.contact_tip.sum())))

flex = 0.30
h_t = set_hand(flex)
for _ in act_to(q_arm, h_t, 80):
    pass
t._refresh_contacts()
print("close: cube_z=%.4f tips=%d" % (t.cube_pos()[2] - c0[2], int(t.contact_tip.sum())))

p = d.site_xpos[wrist].copy()
trace = []
for k in range(1, 81):
    q_arm = ik([p[0], p[1], p[2] + 0.001 * k], q_arm)
    if k % 10 == 0:
        flex += 0.02
        h_t = set_hand(flex)
    for dz, r, done, trunc in act_to(q_arm, h_t, 2):
        pass
    if k % 10 == 0:
        trace.append(round(float(t.cube_pos()[2]) - c0[2], 4))
        print("  +%2dmm cube=%.4f tips=%d r=%.3f" % (k, trace[-1], int(t.contact_tip.sum()), r), flush=True)
for _ in act_to(q_arm, h_t, 50):
    pass
print("hold: cube_z=%.4f" % (t.cube_pos()[2] - c0[2]))
print("max_lift=%.4f" % max(trace + [float(t.cube_pos()[2]) - c0[2]]))
print("metrics", {k: round(v, 4) if isinstance(v, float) else v for k, v in t.get_metrics().items()})
