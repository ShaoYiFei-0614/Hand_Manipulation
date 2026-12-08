# -*- coding: utf-8 -*-
"""用 env.step 的动作管线（非直写 ctrl）走一遍：接近→下探→闭合→抬腕。
目的：给 BC/PPO 生成"与动作管线一致"的示范——此前直写 ctrl 的示范无法被 env.step 复现。"""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from scripts.oracle_grasp2 import Oracle

SCALE = 0.05
ALPHA = 0.5
CFG_PATHS = ["configs/cube_grasp.yaml", "configs/demo50.yaml"]


def ik_target(o, p, q_init):
    import mujoco
    d = o.env.data
    qs, vs = d.qpos.copy(), d.qvel.copy()
    q, _err = o.ik(p, q_init, iters=50)
    d.qpos[:] = qs; d.qvel[:] = vs
    mujoco.mj_forward(o.env.model, d)
    return q


def run(seed=0, hz_hover=0.13, z_grasp=0.085, close_n=40, lift_mm=60, flex=1.0, settle=0, verbose=False):
    cfg = load_configs(CFG_PATHS)
    env = MujocoEnv(cfg, seed=seed)
    env.task.set_cube_mass_scale(1.0)
    o = Oracle(cfg, seed=seed)
    o.env = env; o.t = env.task; o.d = env.data; o.m = env.model
    env.task.rng = np.random.RandomState(seed)
    obs, _ = env.reset()
    c = env.task.cube_pos().copy()
    hand_home = np.array([env.data.ctrl[a] for a in o.hand])
    q_arm = o.arm_q()
    frames = []
    best = 0.0

    def act(p_target, hand_goal, tag):
        nonlocal q_arm, best
        q_arm = ik_target(o, p_target, q_arm)
        goal = np.concatenate([q_arm, np.clip(hand_goal, o.hand_lows, o.hand_highs)])
        ema = env.task._ema.copy()
        q = env.task.joint_pos().copy()
        sc = np.full(26, SCALE)
        sc[6:] = float(env.cfg.get("task", {}).get("action", {}).get("hand_scale", SCALE))
        a = np.clip(((2.0 * goal - ema) - q) / sc, -1.0, 1.0)
        obs, r, d, tr, info = env.step(a)
        best = max(best, float(env.task.cube_min_corner_z()))
        frames.append((obs.copy(), a.copy(), tag, env.data.qpos.copy(), env.data.qvel.copy(), goal.copy()))
        return d or tr

    p = c + np.array([0.0, 0.0, hz_hover])
    done = False
    for _ in range(15):
        if act(p, hand_home, "hover"): done = True; break
    p = c + np.array([0.0, 0.0, z_grasp])
    for i in range(25):
        if act(p, hand_home, "descend"): done = True; break
    for i in range(close_n):
        hg = hand_home.copy()
        f = flex * (i + 1) / close_n
        hg[0::4] += f; hg[2::4] += f; hg[3::4] += 0.7 * f
        if act(p, hg, "close"): done = True; break
    hand_goal = hg.copy()
    for _ in range(settle):
        if act(p, hand_goal, "settle"): done = True; break
    for k in range(lift_mm):
        p = p + np.array([0.0, 0.0, 0.001])
        for _ in range(1):
            if act(p, hand_goal, "lift"): done = True; break
        if done: break
    return best, len(frames), frames


if __name__ == "__main__":
    import yaml
    for hs in (0.15, 0.30):
        cfgp = "configs/cube_grasp.yaml"
        base = yaml.safe_load(open(cfgp, encoding="utf-8"))
        base.setdefault("task", {}).setdefault("action", {})["hand_scale"] = hs
        tmp = ".tmp/cfg_hs.yml"
        yaml.safe_dump(base, open(tmp, "w", encoding="utf-8"), allow_unicode=True)
        import demo_env
        demo_env.CFG_PATHS = [tmp, "configs/demo50.yaml"]
        for z_grasp in (0.075, 0.085):
            for close_n in (8, 15):
                b, n, fr = demo_env.run(seed=0, z_grasp=z_grasp, close_n=close_n)
                print("hs %.2f z %.3f close %d -> best_h %.4f frames %d" % (hs, z_grasp, close_n, b, n), flush=True)
