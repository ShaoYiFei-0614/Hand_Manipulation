# -*- coding: utf-8 -*-
"""cube_spin L0 冒烟：维度、arm 冻结、奖励项可加、reset 稳定性、步进有限性。"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.envs.mujoco_env import MujocoEnv  # noqa: E402
from src.utils.config import load_configs  # noqa: E402


def main():
    cfg_paths = ["configs/cube_spin.yaml"] + sys.argv[1:]
    cfg = load_configs(cfg_paths)
    print("[smoke] configs=%s" % cfg_paths)
    env = MujocoEnv(cfg, seed=0)
    print("[smoke] obs_dim=%d act_dim=%d dt=%.4f" % (env.obs_dim, env.act_dim, env.dt))
    assert env.obs_dim == 95, env.obs_dim
    assert env.act_dim == 20, env.act_dim

    obs, info = env.reset()
    q0 = env.task.joint_pos().copy()
    cube0 = env.task.cube_pos().copy()
    print("[smoke] reset obs %s finite=%s" % (obs.shape, bool(np.isfinite(obs).all())))
    print("[smoke] cube0=%s arm_ref=%s" % (np.round(cube0, 4), np.round(env.task.arm_ref, 3)))
    print("[smoke] contact_any=%s finger_force=%s ncon=%d" % (
        env.task.contact_any, np.round(env.task.finger_force, 2), env.task._ncon_cube))

    # 1) 零动作 60 步：ctrl 应当基本停在 ema，方块不滑落
    drift = []
    for i in range(60):
        obs, r, done, trunc, info = env.step(np.zeros(20, dtype=np.float64))
        drift.append(float(np.linalg.norm(env.task.cube_pos() - cube0)))
        if done or trunc:
            print("[smoke] 零动作在第 %d 步终止: %s" % (i, info.get("failure")))
            break
    print("[smoke] zero-action 60 步: 末漂移 %.4f m, cube_z %.4f, arm_max_dq %.4f, r=%.3f" % (
        drift[-1], env.task.cube_pos()[2],
        float(np.max(np.abs(env.task.joint_pos()[:6] - q0[:6]))), r))
    assert drift[-1] < 0.02, drift[-1]

    # 2) 随机动作 200 步：只检查数值与"臂不动"，回合随时可能终止
    rng = np.random.RandomState(0)
    t0 = time.time()
    terms_sum = {}
    n = 0
    max_arm = 0.0
    for i in range(200):
        a = rng.randn(20) * 0.2
        obs, r, done, trunc, info = env.step(a)
        n += 1
        assert np.isfinite(obs).all(), "obs nan @ %d" % i
        assert np.isfinite(r), "reward nan @ %d" % i
        max_arm = max(max_arm, float(np.max(np.abs(env.task.joint_pos()[:6] - q0[:6]))))
        terms = info.get("reward_terms", {})
        for k, v in terms.items():
            terms_sum[k] = terms_sum.get(k, 0.0) + float(v)
        dense = float(sum(terms.values()))
        one = float(sum(info.get("reward_one_time", {}).values()))
        eff = float(np.clip(dense, -env.task.reward_clip, env.task.reward_clip)) + one
        if abs(eff - r) > 1e-6:
            print("[smoke] reward 不一致 step %d: eff=%.6f r=%.6f" % (i, eff, r))
            break
        if done or trunc:
            print("[smoke] 随机动作第 %d 步终止: %s %s" % (i, info.get("failure"), info.get("reward_one_time")))
            obs, info = env.reset()
            q0 = env.task.joint_pos().copy()
    dt = (time.time() - t0) / max(n, 1)
    print("[smoke] %d 步: %.2f ms/step, arm_max_dq %.4f, 末 metrics=%s" % (
        n, dt * 1000.0, max_arm, {k: round(v, 3) for k, v in env.task.get_metrics().items()}))
    print("[smoke] 奖励项累计: %s" % {k: round(v, 3) for k, v in terms_sum.items()})
    assert max_arm < 0.08, max_arm

    env.close()
    print("[smoke] PASS")


if __name__ == "__main__":
    main()
