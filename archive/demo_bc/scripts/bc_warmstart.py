# -*- coding: utf-8 -*-
"""用脚本 oracle 的成功抓取轨迹做行为克隆，给 PPO 一个"能抬起来"的起点。

思路：oracle 直接写 ctrl；这里把同一套期望 ctrl 反解成 env 的动作
（target = q + 0.05a -> EMA(a=0.5) -> ctrl），于是环境执行的就是 oracle 的动作，
同时得到 (obs, a) 监督对。
"""
import argparse, os, sys
import numpy as np, mujoco, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from src.algorithms.module import ActorCritic

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=40)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--out", default="runs/bc_init.pt")
ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
args = ap.parse_args()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cfg = load_configs(args.config)
env = MujocoEnv(cfg, seed=0)
m, d = env.model, env.data
task = env.task
SCALE, ALPHA = task.action_scale, task.ema_alpha

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "r_wrist_imu_frame")
assert sid >= 0
arm_qadr = task.qpos_adr[:6]
arm_dadr = np.array([m.jnt_dofadr[j] for j in range(6)])
lows, highs = task.joint_lows[:6], task.joint_highs[:6]
act = task.act_ids
hand_lows, hand_highs = task.joint_lows[6:], task.joint_highs[6:]

def ik(target, q0, iters=60):
    q = q0.copy(); err = 9.9
    save_q, save_v = d.qpos.copy(), d.qvel.copy()
    for _ in range(iters):
        d.qpos[arm_qadr] = q
        mujoco.mj_forward(m, d)
        err = float(np.linalg.norm(target - d.site_xpos[sid]))
        if err < 5e-4:
            break
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jacp, None, sid)
        J = jacp[:, arm_dadr]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), target - d.site_xpos[sid])
        q = np.clip(q + 0.6 * dq, lows, highs)
    d.qpos[:] = save_q; d.qvel[:] = save_v
    mujoco.mj_forward(m, d)
    return q, err

def demo_action(ctrl_goal):
    """期望 ctrl -> 动作 a，使 env 内部的 EMA 恰好得到 ctrl_goal。"""
    prev = task._ema if task._ema is not None else ctrl_goal
    target = (ctrl_goal - (1.0 - ALPHA) * prev) / ALPHA
    a = (target - task.joint_pos()) / SCALE
    return np.clip(a, -1.0, 1.0)

RNG = np.random.default_rng(0)
OBS, ACTS, HMAX = [], [], []
for ep in range(args.episodes):
    obs, _ = env.reset()
    q_home = task.home_pose.copy()
    hand_home = q_home[6:].astype(float).copy()
    cube = task.cube_pos().copy()
    dz = 0.09 + RNG.uniform(-0.005, 0.005)
    f0 = 0.30 + RNG.uniform(-0.03, 0.03)
    flex = np.zeros(20)
    for fi in range(4):                      # 四指 J0/J2 闭合 + J3 跟随
        b = 4 + 4 * fi
        flex[b + 0] = f0; flex[b + 2] = f0; flex[b + 3] = 0.7 * f0
    flex[0] = 0.5 * f0; flex[2] = f0; flex[3] = f0   # 拇指
    start = d.site_xpos[sid].copy()
    hover = np.array([cube[0], cube[1], cube[2] + dz])
    q_arm = task.joint_pos()[:6].copy()
    n_approach, n_flex, n_lift, n_hold = 14, 8, 150, 40
    ep_max_h, rew = 0.0, 0.0
    for k in range(n_approach + n_flex + n_lift + n_hold):
        if k < n_approach:
            t = (k + 1) / n_approach
            tgt = start * (1 - t) + hover * t
            q_arm, _ = ik(tgt, q_arm)
            hcmd = hand_home.copy()
        elif k < n_approach + n_flex:
            t = (k - n_approach + 1) / n_flex
            q_arm, _ = ik(hover, q_arm)
            hcmd = hand_home + flex * t
        else:
            j = k - n_approach - n_flex
            rise = min(n_lift, j) * (0.080 / n_lift)     # 1.5cm 内 2.7 帧/mm
            tgt = hover + np.array([0.0, 0.0, rise])
            q_arm, _ = ik(tgt, q_arm)
            extra = 0.02 * (rise / 0.01)                  # 每升 1cm 再收 0.02
            hcmd = hand_home + flex * (1.0 + extra / max(f0, 1e-6))
        ctrl_goal = np.concatenate([q_arm, np.clip(hcmd, hand_lows, hand_highs)])
        a = demo_action(ctrl_goal)
        OBS.append(np.asarray(obs, dtype=np.float32).copy()); ACTS.append(a.astype(np.float32))
        obs, r, done, trunc, info = env.step(a)
        rew += r
        ep_max_h = max(ep_max_h, task.cube_min_corner_z())
        if done or trunc:
            break
    HMAX.append(ep_max_h)
    print("demo ep %2d max_h %.4f ret %+7.1f steps %d" % (ep, ep_max_h, rew, len(ACTS) - sum(len(x) for x in []) if False else 0), flush=True)

HMAX = np.array(HMAX)
print("demo max_h: mean %.4f  best %.4f  >3cm %.0f%%" % (HMAX.mean(), HMAX.max(), 100 * (HMAX > 0.03).mean()))

# ---------------- 行为克隆 ----------------
X = torch.as_tensor(np.asarray(OBS)); Y = torch.as_tensor(np.asarray(ACTS))
print("demos", X.shape, Y.shape)
model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim, hidden=tuple(cfg["ppo"]["hidden"]),
                    log_std_init=cfg["ppo"]["log_std_init"], log_std_min=cfg["ppo"]["log_std_min"],
                    log_std_max=cfg["ppo"]["log_std_max"], symmetric=False)
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
n = X.shape[0]; bs = 256
for ep in range(args.epochs):
    perm = torch.randperm(n); tot = 0.0
    for i in range(0, n, bs):
        idx = perm[i:i + bs]
        pred = model.actor(model.actor_input(X[idx]))
        loss = torch.nn.functional.mse_loss(pred, Y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
    print("bc epoch %d mse %.5f" % (ep, tot / n), flush=True)
torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": 0, "iter": 0,
            "symmetric": False, "bc_mse": None}, args.out)
print("saved", args.out)
