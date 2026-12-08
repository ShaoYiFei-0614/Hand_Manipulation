# -*- coding: utf-8 -*-
"""L2：奖励/终止逐项手算对照。三个固定场景 + 边界场景。"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv

np.set_printoptions(precision=4, suppress=True)
cfg = load_configs(["configs/cube_grasp.yaml"])


def fmt(terms):
    return "  ".join("%s=%+.4f" % (k, v) for k, v in terms.items())


def show(tag, env, terms, extra=""):
    t = env.task
    print("[%s] %s" % (tag, fmt(terms)))
    print("      cube=(%.4f,%.4f,%.4f) h=%.4f wrist_z=%.4f contact(tip/any)=%d/%d pen=%.4f %s"
          % (*t.cube_pos(), t.cube_min_corner_z(), t.body_pos("wrist")[2],
             int(t.contact_tip.sum()), int(t.contact_any.sum()), t.penetration, extra))


# ---------------- 场景 A：home 静止（零动作 20 步）
env = MujocoEnv(cfg, seed=0)
env.reset()
env.task.set_stage(1)
for _ in range(20):
    obs, r, done, trunc, info = env.step(np.zeros(26))
show("A home 静止", env, info["reward_terms"], "r=%.4f" % r)

# ---------------- 场景 B：手指闭合 40 步（压向方块）
env.reset()
for _ in range(40):
    a = np.zeros(26)
    a[6:] = 0.6          # 手 20 关节全部正向（屈曲）
    obs, r, done, trunc, info = env.step(a)
show("B 手指闭合", env, info["reward_terms"], "r=%.4f" % r)
print("      手 20 关节 q:", np.round(env.task.joint_pos()[6:], 3))

# ---------------- 场景 C：方块被直接抬到 5cm（h=0.02）/ 8cm（h=0.05）
for z in (0.06, 0.08, 0.11):
    env.reset()
    t = env.task
    d = env.data
    d.qpos[t.cube_qadr:t.cube_qadr + 3] = (0.55, 0.0, z)
    mujoco.mj_forward(env.model, d)
    t._refresh_contacts()
    obs = t.get_observation()
    r, terms = t.compute_reward(np.zeros(26), np.zeros(26), False)
    show("C 方块 z=%.2f" % z, env, terms, "r=%.4f" % r)

# ---------------- 场景 D：失败判定（在 compute_reward 内部：罚 -10*r_cube_ofr_coeff 后重刷方块）
env.reset()
t = env.task
d = env.data
d.qpos[t.cube_qadr] += 0.40          # 水平推走 0.40 m
mujoco.mj_forward(env.model, d)
r, terms = t.compute_reward(np.zeros(26), np.zeros(26), False, False)
print("[D 推走] r=%+.3f fail=%s one_time=%s（一次性项，不乘 step_coeff）"
      % (r, t._last_fail, {k: round(v, 3) for k, v in t.one_time.items()}))

env.reset()
t = env.task
d = env.data
d.qpos[t.cube_qadr + 2] = 0.019      # 方块中心沉到 0.02 以下 = 掉地
mujoco.mj_forward(env.model, d)
r, terms = t.compute_reward(np.zeros(26), np.zeros(26), False, False)
print("[D 掉地] r=%+.3f fail=%s one_time=%s"
      % (r, t._last_fail, {k: round(v, 3) for k, v in t.one_time.items()}))

# ---------------- 场景 E：超时结算（一次性项，不乘 step_coeff、不 clip）
env.reset()
t = env.task
d = env.data
d.qpos[t.cube_qadr + 2] = 0.08
mujoco.mj_forward(env.model, d)
r_plain, _ = t.compute_reward(np.zeros(26), np.zeros(26), False, False)
r_to, _ = t.compute_reward(np.zeros(26), np.zeros(26), False, True)
print("[E 超时] 无结算 r=%+.3f -> 结算 r=%+.3f delta=%+.3f one_time=%s"
      % (r_plain, r_to, r_to - r_plain, {k: round(v, 3) for k, v in t.one_time.items()}))

# ---------------- 场景 F：观测切片一致性
env.reset()
obs = env.task.get_observation()
critic = obs
actor = np.concatenate([obs[:74], obs[84:]])
print("[F] critic %d actor %d 切片后 84: 应等于 prev_action" % (len(critic), len(actor)))
print("    actor[74:100] == prev_action:", np.allclose(actor[74:100], obs[84:110]))
print("    actor[100:105] == contact    :", np.allclose(actor[100:105], obs[110:115]))
