# -*- coding: utf-8 -*-
"""L0 冒烟：单环境构建 / 维度 / 奖励有限性 / 步进耗时。"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv

cfg = load_configs(["configs/cube_grasp.yaml"])
env = MujocoEnv(cfg, seed=0)
print("obs_dim", env.obs_dim, "act_dim", env.act_dim, "dt", env.dt)
obs, _ = env.reset()
print("obs shape", obs.shape, "finite", np.isfinite(obs).all())
print("obs[:6]", np.round(obs[:6], 4))
print("obs[52:67] tips:\n", np.round(obs[52:67].reshape(5, 3), 4))
print("obs[67:70] cube", np.round(obs[67:70], 4), "obs[110:115] contact", obs[110:115])
print("home jog", np.round(env.task.home_pose[:6], 3), "cmd_lo", np.round(env.task.cmd_lows[:6], 3), "cmd_hi", np.round(env.task.cmd_highs[:6], 3))

n = 200
t0 = time.time()
rews = []
for i in range(n):
    a = np.random.uniform(-1, 1, env.act_dim) * 0.3
    obs, r, done, trunc, info = env.step(a)
    rews.append(r)
    if not np.isfinite(obs).all() or not np.isfinite(r):
        print("NONFINITE at", i, "obs_nan", np.isnan(obs).sum(), "r", r); break
    if done or trunc:
        print("ep end at", i, "r", round(r, 3), info.get("failure"), "terms", {k: round(v, 3) for k, v in info["reward_terms"].items()})
        obs, _ = env.reset()
dt = time.time() - t0
print("steps %d  %.2f ms/step  (%.0f env-steps/s)" % (n, dt / n * 1000, n / dt))
print("reward mean %.4f min %.3f max %.3f" % (np.mean(rews), np.min(rews), np.max(rews)))
print("final terms", {k: round(v, 3) for k, v in info["reward_terms"].items()})
print("metrics", env.task.get_metrics())
