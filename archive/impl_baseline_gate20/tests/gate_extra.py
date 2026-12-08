# -*- coding: utf-8 -*-
"""L1/L2 语义补充检查 M1-M5（只读、不训练）。"""
import argparse, copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
from src.utils.config import load_configs, deep_merge
from src.envs.mujoco_env import MujocoEnv

ok = True
def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))

BASE = load_configs(["configs/cube_grasp.yaml"])

def make_env(over=None):
    cfg = copy.deepcopy(BASE)
    if over:
        cfg = deep_merge(cfg, over)
    return MujocoEnv(cfg, seed=0)

# ---------------- M1：配置真单源（改 YAML 应改变行为）
def m1():
    env = make_env()
    env.reset()
    t = env.task
    def probe(env):
        d = env.data
        d.qpos[t.cube_qadr:t.cube_qadr + 3] = (0.55, 0.0, 0.08)
        mujoco.mj_forward(env.model, d)
        t._refresh_contacts()
        _, terms = t.compute_reward(np.zeros(26), np.zeros(26), False)
        return terms
    base = probe(env)
    check("M1 airborne 基线 = 2.0（coeff 2.0 × clip(20*0.05,0,2)）", abs(base["airborne"] - 2.0) < 1e-6, "%.4f" % base["airborne"])
    env0 = make_env({"task": {"reward": {"r_airborne_coeff": [0.0, 0.0, 0.0]}}})
    env0.reset()
    t = env0.task
    z = probe(env0)
    check("M1 r_airborne_coeff=0 -> airborne 0", abs(z["airborne"]) < 1e-9, "%.6f" % z["airborne"])
    envb = make_env({"task": {"reward": {"r_goal_coeff": [0.0, 0.0, 0.0]}}})
    envb.reset()
    t = envb.task
    zb = probe(envb)["goal"]
    check("M1 r_goal_coeff=0 -> goal 0", abs(zb) < 1e-9, "%.6f" % zb)
    # 失败罚：推走方块 -> 触发 -10*r_cube_ofr_coeff（在 step_coeff 之前）
    envf = make_env({"task": {"reward": {"r_cube_ofr_coeff": [2.0, 2.0, 2.0]}}})
    envf.reset()
    tf = envf.task
    df = envf.data
    df.qpos[tf.cube_qadr] += 0.40
    mujoco.mj_forward(envf.model, df)
    rf, _ = tf.compute_reward(np.zeros(26), np.zeros(26), False)
    ot = getattr(tf, "one_time", {})
    check("M1 失败罚 -10*coeff 一次性、不乘 step_coeff",
          tf._last_fail == "cube_moved" and abs(ot.get("fail", 0.0) + 20.0) < 1e-9,
          "fail=%.3f r=%.3f" % (ot.get("fail", 0.0), rf))
    check("M1 一次性项不进 reward_terms", "fail" not in tf.reward_terms)
    # 静止门控用真实 dt
    check("M1 step_dt == 0.02", abs(env.task.step_dt - 0.02) < 1e-9, "%.4f" % env.task.step_dt)

# ---------------- M2：actor 112 等价 + warmstart 切列
def m2():
    import torch
    from src.algorithms.module import ActorCritic, load_warmstart
    obs = np.random.RandomState(0).randn(122).astype(np.float32)
    m = ActorCritic(obs_dim=122, act_dim=26, hidden=(64, 32), log_std_init=-1.0,
                    log_std_min=-2.3, log_std_max=0.3)
    idx = m.actor_idx
    check("M2 actor_idx == [0:74]+[84:122]", np.array_equal(np.asarray(idx), np.r_[np.arange(74), np.arange(84, 122)]))
    with torch.no_grad():
        o = torch.as_tensor(obs).unsqueeze(0)
        mean122 = m.actor(m.actor_input(o))
        mean112 = m.actor(torch.as_tensor(obs[np.asarray(idx)]).unsqueeze(0))
    check("M2 actor(122 经 index_select) == actor(112)", torch.allclose(mean122, mean112, atol=1e-6))
    with torch.no_grad():
        check("M2 dist(122).mean == 手算 112 均值", torch.allclose(m.dist(o).mean, mean112, atol=1e-6))
    # warmstart：122 宽权重切掉 74:84
    W = m.actor.trunk[0].weight.detach().clone()   # (64,112)
    sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    sd["actor.trunk.0.weight"] = torch.cat([W[:, :74], torch.full((W.shape[0], 10), 999.0), W[:, 74:]], dim=1)
    m2m = ActorCritic(obs_dim=122, act_dim=26, hidden=(64, 32), log_std_init=-1.0,
                      log_std_min=-2.3, log_std_max=0.3)
    load_warmstart(m2m, sd)
    got = m2m.actor.trunk[0].weight.detach()
    check("M2 warmstart 切列正确", torch.allclose(got, W, atol=1e-6) and got.shape == W.shape,
          "shape=%s" % (tuple(got.shape),))

# ---------------- M3：EMA + frame_skip 插值
def m3():
    env = make_env()
    t = env.task
    env.reset()
    q0 = t.joint_pos().copy()
    a = np.zeros(26); a[1] = 1.0
    t.compute_ctrl(a)
    n = env.frame_skip
    goal = t._ctrl_goal.copy()
    start = t._ctrl_start.copy()
    check("M3 起点=当前关节角", np.allclose(start, q0), "max|dq|=%.2e" % np.max(np.abs(start - q0)))
    check("M3 EMA 目标 = start + 0.5*scale*a", abs(goal[1] - (q0[1] + 0.5 * t.action_scale)) < 1e-9,
          "%.6f" % goal[1])
    vals = np.array([t.ctrl_at(k, n)[1] for k in range(1, n + 1)])
    lin = np.diff(np.r_[start[1], vals])
    check("M3 插值线性（10 段等距）", np.max(np.abs(lin - lin[0])) < 1e-9, "step=%.6f" % lin[0])
    check("M3 末段 == EMA 目标", abs(vals[-1] - goal[1]) < 1e-9)
    # env.step 后真实 ctrl 应等于 _ctrl_goal
    env.step(a)
    check("M3 step 后 data.ctrl == _ctrl_goal", np.allclose(env.data.ctrl[t.act_ids], t._ctrl_goal, atol=1e-9))

# ---------------- M4：固定种子逐位复现
def m4():
    e1 = MujocoEnv(copy.deepcopy(BASE), seed=7)
    e2 = MujocoEnv(copy.deepcopy(BASE), seed=7)
    o1, _ = e1.reset(); o2, _ = e2.reset()
    check("M4 reset obs 一致", np.array_equal(o1, o2))
    same = True
    for _ in range(5):
        a = np.zeros(26)
        o1, r1, *_ = e1.step(a)
        o2, r2, *_ = e2.step(a)
        same = same and np.array_equal(o1, o2) and r1 == r2
    check("M4 5 步零动作后 obs/reward 逐位一致", same)
    e3 = MujocoEnv(copy.deepcopy(BASE), seed=8)
    o3, _ = e3.reset()
    check("M4 不同种子初值不同（方块有随机 yaw/位置）", not np.array_equal(o1[67:74], o3[67:74]))

# ---------------- M5：课程深合并
def m5():
    env = make_env()
    t = env.task
    names = list(t.reward_names)
    t.set_stage(1)
    check("M5 项数 == reward_names（%d 项）" % len(names), len(names) == len(t.reward_names) >= 8)
    check("M5 系数数组长度 == 阶段数",
          all(v.size == len(t.stage_defs) for v in t.rcoeff.values()))
    if len(t.stage_defs) > 1:
        t.set_stage(len(t.stage_defs))
        check("M5 末档 r_airborne_coeff = 4.0", abs(t._c("r_airborne_coeff") - 4.0) < 1e-9)
        check("M5 末档 r_special_height = 0.0", abs(t._c("r_special_height")) < 1e-9)
    else:
        check("M5 单档", len(t.stage_defs) == 1, "stages=%d" % len(t.stage_defs))

# ---------------- M6：手部预抓姿态课程 + 起始抬臂
def m6():
    env = make_env()
    t = env.task
    check("M6 屈曲关节数 = 15", t._flex_idx.size == 15, "n=%d" % t._flex_idx.size)
    check("M6 hand_pregrasp 读自 YAML", abs(t.hand_pregrasp - 0.15) < 1e-9, "%.3f" % t.hand_pregrasp)
    check("M6 home_joint_offsets 补齐到 26 维", t.home_joint_offsets.size == 26)
    check("M6 起始抬臂已上移到模型层（reset 偏移为 0）", abs(float(np.abs(t.home_joint_offsets).sum())) < 1e-9)
    check("M6 home_pose joint2 = 2.26（原 2.33，上抬 0.07 rad）",
          abs(float(t.home_pose[1]) - 2.26) < 1e-6, "%.4f" % float(t.home_pose[1]))
    env.reset()
    q = env.data.qpos[t.qpos_adr]
    flex_q = q[t._flex_idx]
    flex_home = t.home_pose[t._flex_idx]
    check("M6 reset 后屈曲角整体高于 home（预抓已生效）",
          float((flex_q - flex_home).mean()) > 0.1,
          "mean +%.3f rad" % float((flex_q - flex_home).mean()))
    # 关闭预抓后应回到 home+偏移
    env2 = make_env({"task": {"reset": {"hand_pregrasp": 0.0}}})
    env2.reset()
    q2 = env2.data.qpos[env2.task.qpos_adr]
    check("M6 hand_pregrasp=0 时屈曲角贴近 home",
          abs(float((q2[env2.task._flex_idx] - env2.task.home_pose[env2.task._flex_idx]).mean())) < 0.05)

# ---------------- M7：无初始穿透 + 手部加权探索
def m7():
    import torch
    from src.algorithms.module import ActorCritic
    env = make_env()
    t = env.task
    worst = 0.0
    n_pen = 0
    for _ in range(40):
        env.reset()
        for i in range(env.data.ncon):
            c = env.data.contact[i]
            if (c.geom1 in t.cube_geoms) or (c.geom2 in t.cube_geoms):
                other = c.geom2 if c.geom1 in t.cube_geoms else c.geom1
                if other != 0:
                    worst = min(worst, float(c.dist))
                    if c.dist < -0.001:
                        n_pen += 1
    check("M7 reset 40 次无手-方块初始穿透（>1 mm）", n_pen == 0, "worst=%.4f m, n=%d" % (worst, n_pen))

    m = ActorCritic(obs_dim=122, act_dim=26, hand_std_gain=2.0)
    sig = (m.log_std + m.log_std_bias).clamp(m.log_std_min, m.log_std_max).exp().detach().numpy()
    check("M7 手部 std 增益 2.0（臂 6 维不变）",
          abs(float(sig[:6].mean()) - np.exp(-1.0)) < 1e-6 and abs(float(sig[6:].mean()) / np.exp(-1.0) - 2.0) < 1e-6,
          "arm %.3f hand %.3f" % (sig[:6].mean(), sig[6:].mean()))
    m1_ = ActorCritic(obs_dim=122, act_dim=26, hand_std_gain=1.0)
    check("M7 gain=1.0 时 bias 全 0（旧 ckpt 兼容）",
          float(m1_.log_std_bias.abs().sum()) == 0.0)
    check("M7 log_std_bias 不写入 state_dict", "log_std_bias" not in m.state_dict())

# ---------------- M8：腕高项 = 高度正奖励 + 平滑下落惩罚（梯度连续）
def m8():
    env = make_env()
    t = env.task
    t.set_stage(len(t.stage_defs))
    f = t.goal_height_term
    zs = np.arange(0.05, 0.301, 0.001)
    r0 = np.array([f(float(z), 0.0) for z in zs])
    d = np.diff(r0)
    check("M8 高度项随腕高单调不减（0.05→0.30 m）", bool((d >= -1e-9).all()),
          "min d=%.2e" % float(d.min()))
    check("M8 允许正奖励（0.30 m 时 > 0）", f(0.30, 0.0) > 0.0, "%.3f" % f(0.30, 0.0))
    check("M8 高于 mid 后确实加分（0.20 > 0.13）", f(0.20, 0.0) > f(0.13, 0.0),
          "%.3f vs %.3f" % (f(0.20, 0.0), f(0.13, 0.0)))
    check("M8 低腕被罚（0.05 < 0.10）", f(0.05, 0.0) < f(0.10, 0.0),
          "%.3f vs %.3f" % (f(0.05, 0.0), f(0.10, 0.0)))
    check("M8 下落速度受罚（-0.30 < 0 < +0.30）",
          f(0.15, -0.30) < f(0.15, 0.0) and f(0.15, 0.30) >= f(0.15, 0.0) - 1e-9,
          "%.3f / %.3f / %.3f" % (f(0.15, -0.30), f(0.15, 0.0), f(0.15, 0.30)))
    # 梯度连续（C1）：在旧实现的折点处（腕高 0.07 / 0.09、vz=0）用两种步长的中心差分
    # 求导，光滑函数的导数与步长无关；有折点（clip/tanh 之外的分段）会随步长跳变。
    def dz(z, h):
        return (f(z + h, 0.0) - f(z - h, 0.0)) / (2.0 * h)
    def dv(v, h):
        return (f(0.12, v + h) - f(0.12, v - h)) / (2.0 * h)
    worst_z, worst_v = 0.0, 0.0
    for z in (0.07, 0.08, 0.09, 0.12, 0.15, 0.20):
        a1, a2 = dz(z, 2e-3), dz(z, 2e-4)
        worst_z = max(worst_z, abs(a1 - a2) / (abs(a2) + 1.0))
    for v in (-0.2, -0.05, 0.0, 0.05, 0.2):
        b1, b2 = dv(v, 5e-3), dv(v, 5e-4)
        worst_v = max(worst_v, abs(b1 - b2) / (abs(b2) + 1.0))
    check("M8 高度方向导数与步长无关（C1，无折点）", worst_z < 5e-3, "max rel diff=%.2e" % worst_z)
    check("M8 速度方向导数与步长无关（C1，无折点）", worst_v < 5e-3, "max rel diff=%.2e" % worst_v)
    bound = t._c("r_goal_height_clip")
    check("M8 软钳位生效（|r| <= bound）",
          float(np.abs(r0).max()) <= bound + 1e-6, "max|r|=%.3f bound=%.2f" % (float(np.abs(r0).max()), bound))
    check("M8 当前 ckpt 状态不再恒等于 0（有梯度）",
          abs(f(0.115, 0.0045) - f(0.125, 0.0045)) > 1e-3,
          "%.4f vs %.4f" % (f(0.115, 0.0045), f(0.125, 0.0045)))

for fn in (m1, m2, m3, m4, m5, m6, m7, m8):
    print("\n--- %s ---" % fn.__name__.upper())
    try:
        fn()
    except Exception as e:
        ok = False
        print("[FAIL] %s 异常: %s" % (fn.__name__, e))
print("\nGATE_EXTRA %s" % ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
