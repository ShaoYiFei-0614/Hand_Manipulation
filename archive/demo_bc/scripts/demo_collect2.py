# -*- coding: utf-8 -*-
"""生成"与动作管线一致"的抓取示范（全部经 env.step，因此可被 PPO/BC 精确复现）。
相比 demo_env.run：额外记录 (obs_pre, a, qpos, qvel, ema, lasta, tag) 供 BC 与 demo 起始态课程使用。
"""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from scripts.oracle_grasp2 import Oracle
from scripts.demo_env import ik_target

ALPHA = 0.5


def run(seed, z_grasp=0.075, close_n=8, lift_mm=80, hold_n=60, flex=1.0, settle=0, mass=1.0,
        cfg_paths=("configs/cube_grasp.yaml", "configs/demo50.yaml")):
    cfg = load_configs(list(cfg_paths))
    env = MujocoEnv(cfg, seed=seed)
    env.task.set_cube_mass_scale(mass)
    o = Oracle(cfg, seed=seed)
    o.env = env; o.t = env.task; o.d = env.data; o.m = env.model
    env.task.rng = np.random.RandomState(seed)
    env.reset()
    c = env.task.cube_pos().copy()
    hand_home = np.array([env.data.ctrl[a] for a in o.hand])
    q_arm = o.arm_q()
    sc = np.full(26, float(cfg["task"]["action"].get("scale", 0.05)))
    sc[6:] = float(cfg["task"]["action"].get("hand_scale", sc[0]))
    rows = []
    best = 0.0
    state = {"done": False, "lasta": np.zeros(26)}

    def act(p_target, hand_goal, tag):
        nonlocal q_arm, best
        if state["done"]:
            return
        q_arm = ik_target(o, p_target, q_arm)
        goal = np.concatenate([q_arm, np.clip(hand_goal, o.hand_lows, o.hand_highs)])
        ema = env.task._ema.copy()
        q = env.task.joint_pos().copy()
        obs_pre = env.task.get_observation().copy()
        a = np.clip(((2.0 * goal - ema) - q) / sc, -1.0, 1.0)
        rows.append((obs_pre, a.copy(), tag,
                     env.data.qpos.copy(), env.data.qvel.copy(), ema.copy(), state["lasta"].copy()))
        state["lasta"] = a.copy()
        _obs, _r, d, tr, _info = env.step(a)
        state["done"] = bool(d or tr)
        best = max(best, float(env.task.cube_min_corner_z()))

    p = c + np.array([0.0, 0.0, 0.13])
    for _ in range(15):
        act(p, hand_home, "hover")
    p = c + np.array([0.0, 0.0, z_grasp])
    for _ in range(25):
        act(p, hand_home, "descend")
    hg = hand_home.copy()
    for i in range(close_n):
        f = flex * (i + 1) / close_n
        hg = hand_home.copy()
        hg[0::4] += f; hg[2::4] += f; hg[3::4] += 0.7 * f
        act(p, hg, "close")
    hand_goal = hg.copy()
    for _ in range(settle):
        act(p, hand_goal, "settle")
    for k in range(lift_mm):
        p = p + np.array([0.0, 0.0, 0.001])
        act(p, hand_goal, "lift")
        if state["done"]:
            break
    # 抬到顶后保持：让示范本身积累正回报（airborne w=2 时保持才划算）
    for k in range(hold_n):
        act(p, hand_goal, "hold")
        if state["done"]:
            break
    return best, rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".tmp/bc_pipe50.npz")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--mass", type=float, default=1.0)
    ap.add_argument("--z", type=float, default=0.075)
    ap.add_argument("--close", type=int, default=8)
    ap.add_argument("--hold", type=int, default=60)
    args = ap.parse_args()
    OBS, ACT, TAG, QP, QV, EM, LA = [], [], [], [], [], [], []
    ok = 0
    bests = []
    for s in range(args.seeds):
        best, rows = run(s, z_grasp=args.z, close_n=args.close, hold_n=args.hold, mass=args.mass)
        bests.append(best)
        print("seed %2d  best_h %.4f  frames %3d  %s" % (s, best, len(rows), "OK" if best > 0.03 else "-"), flush=True)
        if best > 0.03:
            ok += 1
            for r in rows:
                OBS.append(r[0]); ACT.append(r[1]); TAG.append(r[2])
                QP.append(r[3]); QV.append(r[4]); EM.append(r[5]); LA.append(r[6])
    if ok:
        np.savez_compressed(args.out, obs=np.array(OBS, dtype=np.float32), act=np.array(ACT, dtype=np.float32),
                            tag=np.array(TAG), qpos=np.array(QP, dtype=np.float64),
                            qvel=np.array(QV, dtype=np.float64), ema=np.array(EM, dtype=np.float64),
                            lasta=np.array(LA, dtype=np.float32))
    print("success %d/%d frames %d -> %s" % (ok, args.seeds, len(OBS), args.out), flush=True)
