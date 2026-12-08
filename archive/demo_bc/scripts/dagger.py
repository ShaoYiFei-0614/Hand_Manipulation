# -*- coding: utf-8 -*-
"""DAgger：策略在环采样、专家逐帧重标注，聚合数据反复做 BC。

专家 = demo_env 的闭环控制器（IK 到腕部目标 + 分段闭合），但每帧用当前真实 q/ema 反解动作，
因此标签与动作管线一致（这是此前直写 ctrl 示范无法复现的根因）。
"""
import argparse, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np, torch

from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from src.algorithms.module import ActorCritic
from scripts.oracle_grasp2 import Oracle
from scripts.demo_env import ik_target

CFG = ["configs/cube_grasp.yaml", "configs/pipe50.yaml"]


def rollout(env, o, model, seed, beta, rng, z_grasp=0.075, close_n=8, lift_mm=80, flex=1.0,
            phase_reset=True):
    cfg = env.cfg
    env.task.set_cube_mass_scale(1.0)
    env.task.reset_cfg["demo_init_prob"] = 0.0
    env.task.rng = np.random.RandomState(seed)
    obs, _ = env.reset()
    c = env.task.cube_pos().copy()
    hand_home = np.array([env.data.ctrl[a] for a in o.hand])
    q_arm = o.arm_q()
    sc = np.full(26, float(cfg["task"]["action"].get("scale", 0.05)))
    sc[6:] = float(cfg["task"]["action"].get("hand_scale", sc[0]))
    rows = []
    best = 0.0
    done = False
    lasta = np.zeros(26)
    hg = hand_home.copy()

    def target_of(step, p, hand_goal):
        q_arm_n = ik_target(o, p, q_arm)
        return np.concatenate([q_arm_n, np.clip(hand_goal, o.hand_lows, o.hand_highs)])

    p = c + np.array([0.0, 0.0, 0.13])
    seq = []
    for _ in range(15): seq.append(("hover", p, hand_home))
    p = c + np.array([0.0, 0.0, z_grasp])
    for _ in range(25): seq.append(("descend", p, hand_home))
    for i in range(close_n):
        f = flex * (i + 1) / close_n
        hg = hand_home.copy(); hg[0::4] += f; hg[2::4] += f; hg[3::4] += 0.7 * f
        seq.append(("close", p, hg.copy()))
    for k in range(lift_mm):
        p = p + np.array([0.0, 0.0, 0.001])
        seq.append(("lift", p, hg.copy()))
    # 专家之后保持：一直往上抬
    for k in range(60):
        p = p + np.array([0.0, 0.0, 0.001])
        seq.append(("hold", p, hg.copy()))

    for tag, p_t, hand_goal in seq:
        if done:
            break
        goal = target_of(0, p_t, hand_goal)
        ema = env.task._ema.copy(); q = env.task.joint_pos().copy()
        obs_pre = env.task.get_observation().copy()
        a_exp = np.clip(((2.0 * goal - ema) - q) / sc, -1.0, 1.0)
        rows.append((obs_pre, a_exp, env.data.qpos.copy(), env.data.qvel.copy(), ema.copy(), lasta.copy(), tag))
        if rng.random() < beta:
            a = a_exp
        else:
            with torch.no_grad():
                a = model.dist(torch.as_tensor(obs_pre, dtype=torch.float32)[None]).mean.numpy()[0]
        lasta = a.copy()
        obs, r, d, tr, info = env.step(a)
        done = bool(d or tr)
        best = max(best, float(env.task.cube_min_corner_z()))
    return best, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", default="runs/cube_grasp_z1_hand2/bc_pipe/init.pt")
    ap.add_argument("--out", default="runs/cube_grasp_z1_hand2/dagger/init.pt")
    args = ap.parse_args()
    cfg = load_configs(CFG)
    env = MujocoEnv(cfg, seed=0)
    o = Oracle(cfg, seed=0)
    o.env, o.t, o.d, o.m = env, env.task, env.data, env.model
    pcfg = cfg["ppo"]
    model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim,
                        hidden=tuple(pcfg.get("hidden", [512, 256, 128])),
                        log_std_init=float(pcfg.get("log_std_init", -1.0)),
                        log_std_min=float(pcfg.get("log_std_min", -2.3)),
                        log_std_max=float(pcfg.get("log_std_max", 0.3)), symmetric=False)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location="cpu")
        model.load_state_dict(ck.get("model", ck), strict=False)
        print("init from", args.init, flush=True)
    opt = torch.optim.Adam(model.actor.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)
    allX, allA = [], []

    def evaluate(n=6):
        model.eval()
        hs = []
        for s in range(n):
            env.task.set_cube_mass_scale(1.0)
            env.task.reset_cfg["demo_init_prob"] = 0.0
            env.task.rng = np.random.RandomState(100 + s)
            obs, _ = env.reset()
            bh = 0.0
            for t in range(250):
                with torch.no_grad():
                    a = model.dist(torch.as_tensor(obs, dtype=torch.float32)[None]).mean.numpy()[0]
                obs, r, d, tr, info = env.step(a)
                bh = max(bh, float(env.task.cube_min_corner_z()))
                if d or tr:
                    break
            hs.append(bh)
        model.train()
        return float(np.mean(hs)), float(np.max(hs)), float(np.mean(np.array(hs) > 0.03))

    for rnd in range(args.rounds):
        beta = max(0.35, 0.9 - 0.15 * rnd)
        bs = []
        for ep in range(args.episodes):
            best, rows = rollout(env, o, model, seed=rnd * 100 + ep, beta=beta, rng=rng)
            bs.append(best)
            for r in rows:
                allX.append(r[0]); allA.append(r[1])
        print("round %d beta %.2f rollout best_h mean %.4f max %.4f frames %d" % (
            rnd, beta, float(np.mean(bs)), float(np.max(bs)), len(allX)), flush=True)
        X = torch.as_tensor(np.asarray(allX, dtype=np.float32))
        Y = torch.as_tensor(np.asarray(allA, dtype=np.float32))
        n = len(X)
        for ep in range(args.epochs):
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n, 256):
                idx = perm[i:i + 256]
                pred = model.actor(model.actor_input(X[idx]))
                loss = ((pred - Y[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss.detach()) * len(idx)
        mh, mx, sr = evaluate()
        print("round %d bc_mse %.5f  eval mean %.4f max %.4f succ %.2f" % (
            rnd, tot / n, mh, mx, sr), flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save({"model": model.state_dict(), "optimizer": {}, "step": 0, "iter": 0,
                    "cfg": cfg, "symmetric": False, "actor_obs_dim": model.actor_obs_dim}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
