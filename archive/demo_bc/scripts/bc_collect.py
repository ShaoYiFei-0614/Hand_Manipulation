# -*- coding: utf-8 -*-
"""bc_collect：用 oracle 直写 ctrl 的"已证明能抬起"的循环生成示范轨迹。

与 bc_warmstart 的区别：不再经 env.step 反解（EMA 反解会被钳位饱和、PD 滞后），
而是像 oracle_grasp9 一样直接写 d.ctrl 走 mj_step，再在每帧记录
(obs=s_{i-1}, ctrl_goal_i, q_{i-1}, prev=ctrl_goal_{i-1})，最后离线换算成动作标签：
    a_i = clip(((2*goal_i - prev_i) - q_i) / 0.05, -1, 1)
（因为 env 的 EMA 更新是 ema' = 0.5*(q + 0.05*a) + 0.5*ema，要让 ema' == goal 即得此式）
只保留 max_lift > 0.03 的成功回合。
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg
from scripts.oracle_grasp5 import ik_safe

SCALE = 0.05
ALPHA = 0.5


def collect_one(o, seed, dz, flex0, cpc=0.02, per_mm=2, lift_cm=8, verbose=False):
    c = o.reset(seed).copy()
    q = o.arm_q()
    hand_cmd = o.hand_home.copy()
    prev = np.concatenate([q, hand_cmd])
    rows = []

    last_a = np.zeros(26)

    def step_frame(q_arm, hand, tag):
        nonlocal prev, last_a
        goal = np.concatenate([q_arm, np.clip(hand, o.hand_lows, o.hand_highs)])
        obs = o.t.get_observation().copy()
        qnow = o.t.joint_pos().copy()
        a = np.clip(((2.0 * goal - prev) - qnow) / SCALE, -1.0, 1.0)
        # 同时存下该帧状态（qpos/qvel/EMA 目标/上一步动作），供 PPO 的 demo 起始态课程用
        rows.append((obs, a, tag,
                     o.d.qpos.copy(), o.d.qvel.copy(), prev.copy(), last_a.copy()))
        last_a = a.copy()
        o.d.ctrl[o.arm] = goal[:6]
        o.d.ctrl[o.hand] = goal[6:]
        mujoco.mj_step(o.m, o.d, nstep=o.env.frame_skip)
        o.t._refresh_contacts()
        prev = goal

    # 1) 张开手悬停在方块上方 0.12
    q, _ = ik_safe(o, [c[0], c[1], c[2] + 0.12], q)
    for _ in range(20):
        step_frame(q, o.hand_home, "hover")
    # 2) 下探到 dz
    q, _ = ik_safe(o, [c[0], c[1], c[2] + dz], q)
    for _ in range(20):
        step_frame(q, o.hand_home, "descend")
    # 3) 闭合（2 帧跳变，模拟 oracle 的瞬间楔住）
    def hand_at(f):
        h = o.hand_home.copy()
        h[0::4] += f; h[2::4] += f; h[3::4] += f * 0.7
        return h
    hf = hand_at(flex0)
    for _ in range(6):
        step_frame(q, hf, "close")
    tips0 = int(o.t.contact_tip.sum())
    # 4) 抬升，每 1mm 一帧，每 10mm 再闭合一点
    p = o.d.site_xpos[o.wrist].copy()
    flex = flex0
    max_lift = 0.0
    for k in range(1, lift_cm * 10 + 1):
        q, _ = ik_safe(o, [p[0], p[1], p[2] + 0.001 * k], q)
        if k % 10 == 0:
            flex += cpc
            hf = hand_at(flex)
        step_frame(q, hf, "lift")
        lift = float(o.t.cube_min_corner_z())
        max_lift = max(max_lift, lift)
    for _ in range(10):
        step_frame(q, hf, "hold")
    if verbose:
        print("  tips0=%d max_lift=%.4f n=%d" % (tips0, max_lift, len(rows)), flush=True)
    return rows, max_lift, tips0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".tmp/bc_demos.npz")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--min-lift", type=float, default=0.03)
    ap.add_argument("--mass", type=float, default=1.0)
    ap.add_argument("--dzs", default="0.075,0.085")
    ap.add_argument("--flexs", default="0.7,1.0,1.3")
    ap.add_argument("--cpc", type=float, default=0.04)
    args = ap.parse_args()
    o = Oracle(load_cfg(["configs/cube_grasp.yaml"]))
    o.env.task.set_cube_mass_scale(args.mass)   # 必须在每次 reset 之前（mj_setConst 会复位 qpos）
    print("cube mass scale", args.mass, flush=True)
    best, all_obs, all_act, all_q, all_v, all_e, all_la = [], [], [], [], [], [], []
    per_demo = []
    tag_of = {}
    n_ok = 0
    dzs = [float(v) for v in args.dzs.split(",")]
    flexs = [float(v) for v in args.flexs.split(",")]
    n_cfg = args.seeds * len(dzs) * len(flexs)
    for seed in range(args.seeds):
        for dz in dzs:
            for f0 in flexs:
                rows, ml, tips = collect_one(o, seed, dz, f0, cpc=args.cpc)
                print("seed %d dz %.3f f0 %.2f -> max_lift %.4f tips %d"
                      % (seed, dz, f0, ml, tips), flush=True)
                if ml > args.min_lift and len(rows) < 400:
                    n_ok += 1
                    all_obs.append(np.stack([r[0] for r in rows]))
                    all_act.append(np.stack([r[1] for r in rows]))
                    for tg in set(r[2] for r in rows):
                        tag_of[tg] = tag_of.get(tg, 0) + sum(1 for r in rows if r[2] == tg)
                    per_demo.append(dict(seed=seed, dz=dz, f0=f0, max_lift=ml, obs=np.stack([r[0] for r in rows]), act=np.stack([r[1] for r in rows])))
                    all_q.append(np.stack([r[3] for r in rows]))
                    all_v.append(np.stack([r[4] for r in rows]))
                    all_e.append(np.stack([r[5] for r in rows]))
                    all_la.append(np.stack([r[6] for r in rows]))
    print("成功 %d / %d" % (n_ok, n_cfg), flush=True)
    if n_ok == 0:
        print("没有成功回合，不保存"); return
    X = np.concatenate(all_obs); Y = np.concatenate(all_act)
    print("demos", X.shape, Y.shape, "phase frames", tag_of)
    payload = dict(obs=X, act=Y,
                   qpos=np.concatenate(all_q), qvel=np.concatenate(all_v),
                   ema=np.concatenate(all_e), lasta=np.concatenate(all_la))
    for i, dm in enumerate(per_demo):
        payload['obs%d' % i] = dm['obs']
        payload['act%d' % i] = dm['act']
        payload['meta%d' % i] = np.array([dm['seed'], dm['dz'], dm['f0'], dm['max_lift']], dtype=np.float64)
    np.savez_compressed(args.out, **payload)
    print("saved", args.out)


if __name__ == "__main__":
    main()
