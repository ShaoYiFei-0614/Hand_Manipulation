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
    # r_lift 的激活门是配置项（默认 2.0 = 历史口径）；用冻结参考实现锁逐位一致
    def _ref_lift(chr_, rc, gate, slope):
        s = 1.0 / (1.0 + np.exp(-slope * chr_ * (rc - gate)))
        return float(np.clip(25.0 * s * chr_, -1.0, 1.0))

    check("M1 r_lift_gate 默认 2.0", abs(t._c("r_lift_gate") - 2.0) < 1e-12, "%.3f" % t._c("r_lift_gate"))
    # stage1 slope=150：与冻结的旧实现（硬编码门 2.0）逐位一致
    for ch, rc in ((0.04, 1.8), (-0.01, 1.8), (0.06, 2.4), (0.02, 0.9)):
        check("M1 lift 与冻结参考逐位一致 s150 chr=%.2f rc=%.1f" % (ch, rc),
              abs(t.lift_term(ch, rc) - _ref_lift(ch, rc, 2.0, 150.0)) < 1e-12,
              "%.12f vs %.12f" % (t.lift_term(ch, rc), _ref_lift(ch, rc, 2.0, 150.0)))
    # 符号只由 chr 决定（sigmoid>0，门只调幅）
    check("M1 lift 符号==sign(chr)", t.lift_term(0.04, 0.0) > 0.0 and t.lift_term(-0.01, 3.0) < 0.0,
          "%.4f / %.4f" % (t.lift_term(0.04, 0.0), t.lift_term(-0.01, 3.0)))
    # stage3 slope=60（实际训练末档）：同一状态只改门，抬升项应变松且逐位等于参考
    t._on_stage_change(3)
    check("M1 stage3 slope==60", abs(t._c("r_contact_slope") - 60.0) < 1e-12, "%.1f" % t._c("r_contact_slope"))
    base_lift = t.lift_term(0.04, 1.8)
    envg = make_env({"task": {"reward": {"r_lift_gate": [1.5, 1.5, 1.5]}}})
    envg.reset()
    tg = envg.task
    tg._on_stage_change(3)
    check("M1 stage3 lift 与冻结参考逐位一致", abs(tg.lift_term(0.04, 1.8) - _ref_lift(0.04, 1.8, 1.5, 60.0)) < 1e-12,
          "%.12f vs %.12f" % (tg.lift_term(0.04, 1.8), _ref_lift(0.04, 1.8, 1.5, 60.0)))
    check("M1 stage3 gate1.5 抬升项 > gate2.0 且贴地仍为负",
          tg.lift_term(0.04, 1.8) > base_lift + 0.2 and tg.lift_term(-0.01, 1.8) < 0.0,
          "%.3f vs %.3f / %.3f" % (tg.lift_term(0.04, 1.8), base_lift, tg.lift_term(-0.01, 1.8)))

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

# ---------------- M9：夹持分 r_grip（侧向 + 对向接触）
def m9():
    env = make_env()
    env.reset()
    t = env.task
    # 默认 coeff = 0：不覆盖配置时 grip 项恒 0，总奖励与旧口径一致
    check("M9 默认 r_grip_coeff == 0", abs(t._c("r_grip_coeff")) < 1e-12, "%.3f" % t._c("r_grip_coeff"))
    n = np.zeros((5, 3))
    check("M9 无接触 -> 0", abs(t.grip_term(n)) < 1e-12, "%.3f" % t.grip_term(n))
    # 纯压顶（法线全 +z）：不是侧向 -> 0 分
    n_top = np.tile(np.array([0.0, 0.0, 1.0]), (5, 1))
    check("M9 纯压顶 -> 0（压顶不算夹持）", abs(t.grip_term(n_top)) < 1e-12, "%.3f" % t.grip_term(n_top))
    # 常量本身也要钉住：阈值/系数被改小改大都会让判据失真
    check("M9 GRIP_PEN_FULL == 5e-4", abs(t.GRIP_PEN_FULL - 5e-4) < 1e-15, "%.1e" % t.GRIP_PEN_FULL)
    check("M9 GRIP_COV == 0.15", abs(t.GRIP_COV - 0.15) < 1e-12, "%.3f" % t.GRIP_COV)
    check("M9 GRIP_SIDE_DOT == 0.6（三条阈值断言只把常量夹在 (0.55,0.6]，这里唯一钉住）",
          abs(t.GRIP_SIDE_DOT - 0.6) < 1e-15, "%.3f" % t.GRIP_SIDE_DOT)
    # 单指侧面：0.15（小于单指 contact 的 0.3 raw = 0.6*0.5）
    n1 = np.zeros((5, 3)); n1[1] = [1.0, 0.0, 0.0]
    check("M9 单侧面 -> 0.15", abs(t.grip_term(n1) - 0.15) < 1e-12, "%.4f" % t.grip_term(n1))
    # 两指对向（+x / -x）：0.15*2 + 1.0 = 1.3（峰值）
    n2 = np.zeros((5, 3)); n2[0] = [-1.0, 0.0, 0.0]; n2[1] = [1.0, 0.0, 0.0]
    check("M9 两指对向 -> 1.3", abs(t.grip_term(n2) - 1.3) < 1e-9, "%.4f" % t.grip_term(n2))
    # 两指垂直（+x / +y）：0.15*2 + 0 = 0.3
    n3 = np.zeros((5, 3)); n3[0] = [0.0, 1.0, 0.0]; n3[1] = [1.0, 0.0, 0.0]
    check("M9 两指垂直 -> 0.3", abs(t.grip_term(n3) - 0.3) < 1e-12, "%.4f" % t.grip_term(n3))
    # 5 指同向：只有覆盖率分（封顶 2 指），无对向分
    n5 = np.tile(np.array([1.0, 0.0, 0.0]), (5, 1))
    check("M9 五指同向 -> 0.3", abs(t.grip_term(n5) - 0.3) < 1e-12, "%.4f" % t.grip_term(n5))
    # 覆盖率封顶：3 指 +x + 2 指 -x -> min(5,2) 侧向分 + 1.0 对向 = 1.3
    n6 = np.tile(np.array([1.0, 0.0, 0.0]), (5, 1)); n6[3:] = [-1.0, 0.0, 0.0]
    check("M9 上限 1.3", abs(t.grip_term(n6) - 1.3) < 1e-9, "%.4f" % t.grip_term(n6))
    # 侧向阈值（0.55 必中 / 0.6 刀锋 / 0.65 必不中）
    n7 = np.zeros((5, 3)); n7[0] = [0.83516465, 0.0, 0.55]
    check("M9 |n_z|/|n|=0.55 算侧向 -> 0.15", abs(t.grip_term(n7) - 0.15) < 1e-9, "%.4f" % t.grip_term(n7))
    n7b = np.zeros((5, 3)); n7b[0] = [0.8, 0.0, 0.6]
    check("M9 |n_z|/|n|=0.6 视为非侧向 -> 0", abs(t.grip_term(n7b)) < 1e-12, "%.4f" % t.grip_term(n7b))
    n7c = np.zeros((5, 3)); n7c[0] = [0.75993421, 0.0, 0.65]
    check("M9 |n_z|/|n|=0.65 非侧向 -> 0", abs(t.grip_term(n7c)) < 1e-12, "%.4f" % t.grip_term(n7c))
    # 平滑深度权重 w = clip(pen/0.5mm, 0, 1)：浅碰只拿部分分，压深拿满
    p1 = np.zeros(5); p1[1] = 5e-5
    check("M9 穿透 0.05mm -> w=0.1 -> 0.015", abs(t.grip_term(n1, p1) - 0.015) < 1e-12, "%.4f" % t.grip_term(n1, p1))
    p2 = np.zeros(5); p2[1] = 2.5e-4
    check("M9 穿透 0.25mm -> w=0.5 -> 0.075", abs(t.grip_term(n1, p2) - 0.075) < 1e-12, "%.4f" % t.grip_term(n1, p2))
    p3 = np.zeros(5); p3[1] = 2e-3
    check("M9 穿透 2mm -> w 封顶 -> 0.15", abs(t.grip_term(n1, p3) - 0.15) < 1e-12, "%.4f" % t.grip_term(n1, p3))
    # 对向度也要按 w 缩放：w0=0.5, w1=1.0 -> 0.15*1.5 + 0.5*1.0 = 0.725
    p4 = np.zeros(5); p4[0] = 2.5e-4; p4[1] = 1e-3
    check("M9 对向度按权重缩放 -> 0.725", abs(t.grip_term(n2, p4) - 0.725) < 1e-9, "%.4f" % t.grip_term(n2, p4))
    # 回归：同一手指同时压顶（更深）+ 擦侧（更浅），侧向缓存不能被吞掉
    depth = np.full(5, -1.0); sdep = np.full(5, -1.0)
    t.contact_normal[:] = 0.0; t.side_normal[:] = 0.0; t.side_pen[:] = 0.0
    t._note_contact(2, 1, 0.0133, np.array([0.0, 0.0, 1.0]), depth, sdep)
    t._note_contact(2, 0, 0.0107, np.array([-1.0, 0.0, 0.0]), depth, sdep)
    check("M9 _note_contact：更深的顶面不吞侧面",
          abs(float(t.side_pen[2]) - 0.0107) < 1e-12 and abs(float(t.side_normal[2][0]) + 1.0) < 1e-12
          and abs(float(t.contact_normal[2][2]) - 1.0) < 1e-12
          and abs(t.grip_term(t.side_normal, t.side_pen) - 0.15) < 1e-9,
          "side_pen=%.4f side_n=%s" % (t.side_pen[2], t.side_normal[2]))
    # 覆盖配置后生效（单源）
    env2 = make_env({"task": {"reward": {"r_grip_coeff": [1.0, 1.0, 1.0]}}})
    env2.reset()
    check("M9 覆盖配置后 coeff == 1", abs(env2.task._c("r_grip_coeff") - 1.0) < 1e-12, "%.3f" % env2.task._c("r_grip_coeff"))
    # 接触缓存形状（侧向单独缓存，压顶不吞侧向）
    check("M9 接触缓存形状 (5,3)/(5,3)/(5,)",
          env.task.contact_normal.shape == (5, 3) and env.task.side_normal.shape == (5, 3)
          and env.task.side_pen.shape == (5,))
    # 集成断言：compute_reward 真的把 side_normal/side_pen 接到 terms["grip"]
    t2 = env2.task
    t2.side_normal[:] = 0.0; t2.side_pen[:] = 0.0
    t2.side_normal[0] = [-1.0, 0.0, 0.0]; t2.side_normal[1] = [1.0, 0.0, 0.0]
    t2.side_pen[0] = 3e-3; t2.side_pen[1] = 3e-3
    _, terms2 = t2.compute_reward(np.zeros(env2.act_dim), np.zeros(env2.act_dim))
    want = t2._c("r_grip_coeff") * t2.grip_term(t2.side_normal, t2.side_pen)
    got = float(terms2.get("grip", float("nan")))
    check("M9 terms[grip] == coeff*grip_term(side_normal, side_pen)（集成）",
          abs(got - want) < 1e-9 and got > 0.1, "got=%.4f want=%.4f" % (got, want))
    # 回归：每步刷新必须把侧向缓存清零（有人删掉 task.py 的 side_normal/side_pen 清零就会红）
    t2.side_pen[:] = 0.5
    t2.side_normal[:] = 1.0
    t2.contact_normal[:] = 1.0
    t2._refresh_contacts()
    check("M9 _refresh_contacts 每步清零 side_normal/side_pen/contact_normal",
          float(np.abs(t2.side_pen).max()) == 0.0 and float(np.abs(t2.side_normal).max()) == 0.0
          and float(np.abs(t2.contact_normal).max()) == 0.0,
          "side_pen=%s side_n=%s" % (float(np.abs(t2.side_pen).max()), float(np.abs(t2.side_normal).max())))
    # 默认 coeff=0 时 terms["grip"] 恒 0（即使侧向缓存非空）
    t.side_normal[0] = [-1.0, 0.0, 0.0]; t.side_pen[0] = 3e-3
    _, terms0 = t.compute_reward(np.zeros(env.act_dim), np.zeros(env.act_dim))
    got0 = float(terms0.get("grip", float("nan")))
    check("M9 默认 coeff=0 时 terms[grip]==0（逐位不变）", got0 == 0.0, "%.3f" % got0)

def m10():
    """M10 示范起始态课程（demo_frames / demo_init_prob）"""
    # 默认（无 demo_frames）：不加载
    env0 = make_env({"task": {"reset": {"demo_init_prob": 1.0}}})
    t0 = env0.task
    check("M10 无 demo_frames 时不加载", t0._demo is None, "demo=%s" % (t0._demo,))
    t0.reset()
    check("M10 无 demo 时 prob=1.0 也不炸（走普通随机化）", t0._demo is None)

    # 覆盖配置：加载 npz 并按 prob=1.0 用示范帧开局
    env = make_env({"task": {"reset": {"demo_frames": "archive/demo_bc/data/bc_pipe50h.npz",
                                       "demo_init_prob": 1.0}}})
    t = env.task
    ok_load = t._demo is not None and len(t._demo["qpos"]) > 100
    check("M10 加载 demo_frames", ok_load, "n=%s" % (None if t._demo is None else len(t._demo["qpos"])))
    if ok_load:
        z = np.load("archive/demo_bc/data/bc_pipe50h.npz")
        t.reset()
        d = env.data
        diff = np.abs(z["qpos"] - d.qpos[None, :]).max(axis=1)
        i = int(np.argmin(diff))
        check("M10 prob=1.0 时 qpos 精确落在某个示范帧上",
              float(diff[i]) < 1e-12, "best=%.3e idx=%d" % (float(diff[i]), i))
        check("M10 last_action 同步为示范帧的 lasta",
              float(np.abs(t.last_action - z["lasta"][i].astype(np.float64)).max()) < 1e-6,
              "max=%.2e" % float(np.abs(t.last_action - z["lasta"][i].astype(np.float64)).max()))
        check("M10 ctrl 与 _ema 一致（clip 后）",
              float(np.abs(d.ctrl[t.act_ids] - np.clip(t._ema, t.ctrl_lows, t.ctrl_highs)).max()) < 1e-12)
        body_z = float(d.qpos[t.cube_qadr + 2])
        check("M10 指标诚实：示范帧里方块的抬升不计入 ever_lift/max_h",
              float(t._ever_lift) == 0.0 and float(t._max_h) == 0.0,
              "cube_z=%.3f ever=%s max_h=%.4f" % (body_z, t._ever_lift, t._max_h))
        check("M10 cube_start_xy 取示范帧的方块位置（避免瞬时 move 罚）",
              float(np.abs(t._cube_start_xy - d.qpos[t.cube_qadr:t.cube_qadr + 2]).max()) < 1e-12)
        # prob=0 时不触发
        t.reset_cfg["demo_init_prob"] = 0.0
        t.reset()
        diff0 = np.abs(z["qpos"] - d.qpos[None, :]).max(axis=1)
        check("M10 prob=0 时不从示范帧开局", float(diff0.min()) > 1e-9, "min=%.2e" % float(diff0.min()))

    # stage 逐档覆盖 demo_init_prob
    env2 = make_env({"task": {"reset": {"demo_frames": "archive/demo_bc/data/bc_pipe50h.npz"}},
                     "stages": [{"name": "a", "frac": 0.4, "demo_init_prob": 0.5},
                                {"name": "b", "frac": 0.7, "demo_init_prob": 0.2},
                                {"name": "c", "frac": 1.0}]})
    t2 = env2.task
    t2._on_stage_change(1)
    check("M10 stage1 demo_init_prob=0.5", abs(float(t2.reset_cfg.get("demo_init_prob", -1)) - 0.5) < 1e-12,
          "%s" % t2.reset_cfg.get("demo_init_prob"))
    t2._on_stage_change(2)
    check("M10 stage2 demo_init_prob=0.2", abs(float(t2.reset_cfg.get("demo_init_prob", -1)) - 0.2) < 1e-12,
          "%s" % t2.reset_cfg.get("demo_init_prob"))
    t2._on_stage_change(1)
    t2.stage_defs[1] = {"name": "b", "frac": 1.0}
    t2._on_stage_change(2)
    check("M10 stage 未写 demo_init_prob 时保留上一档值",
          abs(float(t2.reset_cfg.get("demo_init_prob", -1)) - 0.5) < 1e-12,
          "%s" % t2.reset_cfg.get("demo_init_prob"))


def m10b():
    """M10b 示范起始态的抬升指标诚实性（_lift_ref 基线）"""
    env = make_env({"task": {"reset": {"demo_frames": "archive/demo_bc/data/bc_pipe50h.npz",
                                       "demo_init_prob": 1.0}}})
    t = env.task
    assert t._demo is not None
    # 找一个"方块已在空中"的示范帧开局
    for _ in range(200):
        t.reset()
        if float(env.data.qpos[t.cube_qadr + 2]) > 0.05:
            break
    z0 = float(env.data.qpos[t.cube_qadr + 2])
    check("M10b 找到空中开局的示范帧", z0 > 0.05, "cube_z=%.3f" % z0)
    check("M10b 空中开局不白拿 ever_lift", float(t._ever_lift) == 0.0)
    hm = float(t.cube_min_corner_z())
    check("M10b 空中开局 _lift_ref 记为方块最低角高度", abs(float(t._lift_ref) - hm) < 1e-9,
          "ref=%.4f h_min=%.4f" % (float(t._lift_ref), hm))
    done = False
    for _ in range(3):
        out = env.step(np.zeros(env.act_dim))
        done = bool(out[2]) or bool(out[3])
        if done:
            break
    if not done:
        check("M10b 保持在空中 3 步后仍不算 ever_lift（只算新增抬升）",
              float(t._ever_lift) == 0.0, "ever=%s max_h=%.4f" % (t._ever_lift, t._max_h))
        check("M10b max_h 只记新增抬升（应在 1cm 内）", float(t._max_h) < 0.01, "max_h=%.4f" % t._max_h)
    # 普通回合 _lift_ref 必须为 0（不得影响历史口径）
    env2 = make_env()
    t2 = env2.task
    t2.reset()
    check("M10b 普通回合 _lift_ref == 0", float(t2._lift_ref) == 0.0)


def m10c():
    """M10c 评审 B1/B2 回归：空中开局不白拿 airborne、重刷后基线归零、stage 映射"""
    env = make_env({"task": {"reset": {"demo_frames": "archive/demo_bc/data/bc_pipe50h.npz",
                                       "demo_init_prob": 1.0}}})
    t = env.task
    for _ in range(300):
        t.reset()
        if float(env.data.qpos[t.cube_qadr + 2]) > 0.05:
            break
    _, terms = t.compute_reward(np.zeros(env.act_dim), np.zeros(env.act_dim))
    check("M10c 空中开局首步 airborne == 0（奖励已相对化）",
          abs(float(terms.get("airborne", float("nan")))) < 1e-12,
          "air=%.4f" % float(terms.get("airborne", float("nan"))))
    check("M10c 空中开局首步 lift < 0（chr=0-0.01）",
          float(terms.get("lift", 0.0)) < 0.0, "lift=%.4f" % float(terms.get("lift", 0.0)))

    # B2：重刷后方块回到地面，抬升基线必须归零
    t._reset_cube_in_place()
    hm = float(t.cube_min_corner_z())
    check("M10c _reset_cube_in_place 后 _lift_ref 归零",
          abs(float(t._lift_ref) - max(0.0, hm)) < 1e-12 and float(t._lift_ref) < 1e-6,
          "ref=%.6f h_min=%.6f" % (float(t._lift_ref), hm))
    # 归零后抬 3cm 必须能记到 ever_lift
    t._lift_ref = 0.0
    d = env.data
    d.qpos[t.cube_qadr + 2] += 0.03
    mujoco.mj_forward(env.model, d)
    t.compute_reward(np.zeros(env.act_dim), np.zeros(env.act_dim))
    check("M10c 基线归零后 3cm 抬升记入 max_h（≥0.02）", float(t._max_h) > 0.02,
          "max_h=%.4f" % float(t._max_h))

    # 地面帧开局：基线应≈0（与空中帧区分）
    for _ in range(300):
        t.reset()
        if float(env.data.qpos[t.cube_qadr + 2]) < 0.04:
            break
    check("M10c 地面帧开局 _lift_ref ≈ 0", float(t._lift_ref) < 1e-6,
          "ref=%.6f" % float(t._lift_ref))

    # stage 映射（configs/demo1.yaml 的 frac 必须对应 0-7M / 7-14M / 14-20M）
    from src.utils.config import load_configs
    from src.train.train_ppo import resolve_stage
    st = load_configs(["configs/cube_grasp.yaml", "configs/demo1.yaml"])["stages"]
    got = [resolve_stage(st, f) for f in (0.34, 0.35, 0.69, 0.70, 0.71, 0.99)]
    check("M10c demo1.yaml 的 frac -> stage 映射 1/2/2/3/3/3",
          got == [1, 2, 2, 3, 3, 3], "%s" % (got,))
    ts = load_configs(["configs/cube_grasp.yaml", "configs/demo1.yaml"])
    check("M10c demo1.yaml 自带 total_steps=20M（复现不靠 CLI）",
          int(ts.get("train", {}).get("total_steps", 0)) == 20000000,
          "%s" % ts.get("train", {}).get("total_steps"))


def m11():
    """M11 手部绝对目标动作（hand_abs / hand_abs_scale）"""
    # 默认关闭，且与增量式定义逐位一致（历史基线不许动）
    env = make_env()
    t = env.task
    env.reset()
    check("M11 默认 hand_abs=False", t.hand_abs is False)
    a = np.linspace(-0.5, 0.5, env.act_dim)
    q = t.joint_pos()
    t._ema = None
    got = t.compute_ctrl(a)
    scale = np.full(env.act_dim, t.action_scale)
    scale[6:] = t.hand_scale
    want = np.clip(q + scale * a, t.cmd_lows, t.cmd_highs)
    check("M11 默认模式 ctrl == clip(q + scale*a)（逐位）",
          float(np.abs(got - want).max()) < 1e-12, "max=%.2e" % float(np.abs(got - want).max()))

    env2 = make_env({"task": {"action": {"hand_abs": True, "hand_abs_scale": 0.7}}})
    t2 = env2.task
    env2.reset()
    check("M11 hand_abs=True 生效", t2.hand_abs is True)
    check("M11 hand_ref 形状 (20,) 且在指令范围内",
          t2.hand_ref is not None and t2.hand_ref.shape == (env2.act_dim - 6,)
          and bool(np.all(t2.hand_ref >= t2.cmd_lows[6:] - 1e-12))
          and bool(np.all(t2.hand_ref <= t2.cmd_highs[6:] + 1e-12)),
          "%s" % (None if t2.hand_ref is None else t2.hand_ref.round(3),))
    z = np.zeros(env2.act_dim)
    t2._ema = None
    g0 = t2.compute_ctrl(z)
    check("M11 a=0 时手指目标 == hand_ref（保持预抓）",
          float(np.abs(g0[6:] - t2.hand_ref).max()) < 1e-12,
          "max=%.2e" % float(np.abs(g0[6:] - t2.hand_ref).max()))
    a2 = np.zeros(env2.act_dim); a2[6:] = 0.5
    t2._ema = None
    g1 = t2.compute_ctrl(a2)
    wc = np.clip(t2.hand_ref + 0.7 * 0.5, t2.cmd_lows[6:], t2.cmd_highs[6:])
    check("M11 手指目标 = hand_ref + hand_abs_scale*a",
          float(np.abs(g1[6:] - wc).max()) < 1e-12, "max=%.2e" % float(np.abs(g1[6:] - wc).max()))
    q2 = t2.joint_pos()
    wa = np.clip(q2[:6] + t2.action_scale * a2[:6], t2.cmd_lows[:6], t2.cmd_highs[:6])
    check("M11 手臂仍是增量式 q + scale*a",
          float(np.abs(g1[:6] - wa).max()) < 1e-12, "max=%.2e" % float(np.abs(g1[:6] - wa).max()))

    # 饱和：大动作被裁到指令上限（不会穿关节范围）
    a3 = np.zeros(env2.act_dim); a3[6:] = 10.0
    t2._ema = None
    g3 = t2.compute_ctrl(a3)
    check("M11 大动作裁到 cmd_highs", float(np.abs(g3[6:] - t2.cmd_highs[6:]).max()) < 1e-12)

    # 关键性质：常值动作下手指目标不随实测 q 漂移（增量式会漂）
    env2.reset()
    t2 = env2.task
    tgt = np.zeros(env2.act_dim); tgt[6:] = 1.0
    hist = []
    for _ in range(40):
        out = env2.step(tgt)
        hist.append(env2.task.ctrl_goal[6:].copy())
        if bool(out[2]) or bool(out[3]):
            break
    hist = np.array(hist)
    # 前几步是 EMA 从 hand_ref 收敛到目标的过程（正常），收敛后必须一动不动
    check("M11 常值动作下手指目标不漂移（后 10 步 std < 1e-6）",
          float(hist[-10:].std(axis=0).max()) < 1e-6, "std=%.2e" % float(hist[-10:].std(axis=0).max()))
    wc2 = np.clip(t2.hand_ref + 0.7 * 1.0, t2.cmd_lows[6:], t2.cmd_highs[6:])
    check("M11 %d 步后手指目标收敛到 hand_ref+0.7（EMA 几何收敛）" % len(hist),
          float(np.abs(hist[-1] - wc2).max()) < 1e-3,
          "max=%.2e" % float(np.abs(hist[-1] - wc2).max()))

    # 实际控制量：ctrl_goal 稳定不等于发下去的指令稳定（要看 d.ctrl 与实测 q）
    check("M11 常值动作下 d.ctrl 手部 == ctrl_goal（frame_skip 末段）",
          float(np.abs(env2.data.ctrl[env2.task.act_ids][6:] - env2.task.ctrl_goal[6:]).max()) < 1e-12,
          "max=%.2e" % float(np.abs(env2.data.ctrl[env2.task.act_ids][6:] - env2.task.ctrl_goal[6:]).max()))
    qerr = float(np.abs(env2.task.joint_pos()[6:] - env2.task.ctrl_goal[6:]).max())
    check("M11 手跟随误差有界（<1.5 rad；被方块顶住会 stall）", qerr < 1.5, "qerr=%.3f" % qerr)

    # settle_steps > 0 时参考姿态必须跟随 settle 后的实测姿态
    env4 = make_env({"task": {"action": {"hand_abs": True}, "reset": {"settle_steps": 10}}})
    env4.reset()
    t4 = env4.task
    check("M11 settle 后 hand_ref == 实测手姿态",
          float(np.abs(t4.hand_ref - t4.joint_pos()[6:]).max()) < 1e-9,
          "max=%.2e" % float(np.abs(t4.hand_ref - t4.joint_pos()[6:]).max()))

    # demo 分支：hand_ref 必须跟着示范帧走（否则 a=0 会把手指拉回预抓）
    env3 = make_env({"task": {"action": {"hand_abs": True},
                              "reset": {"demo_frames": "archive/demo_bc/data/bc_pipe50h.npz",
                                        "demo_init_prob": 1.0}}})
    t3 = env3.task
    env3.reset()
    zz = np.load("archive/demo_bc/data/bc_pipe50h.npz")
    dd = np.abs(zz["qpos"] - env3.data.qpos[None, :]).max(axis=1)
    i3 = int(np.argmin(dd))
    want3 = np.clip(zz["ema"][i3][6:], t3.cmd_lows[6:], t3.cmd_highs[6:])
    check("M11 demo 开局后 hand_ref == 示范帧 ema 手部",
          float(np.abs(t3.hand_ref - want3).max()) < 1e-12,
          "max=%.2e" % float(np.abs(t3.hand_ref - want3).max()))

    # hand_abs 但未 reset：必须显式报错，不许静默退化成增量式
    env5 = make_env({"task": {"action": {"hand_abs": True}}})
    raised = False
    try:
        env5.task.compute_ctrl(np.zeros(env5.act_dim))
    except RuntimeError:
        raised = True
    check("M11 hand_abs 未 reset 时 compute_ctrl 抛 RuntimeError", raised)

    # 配置单源：configs/handa.yaml 真能打开（复现不靠手改代码）
    from src.utils.config import load_configs
    cfg = load_configs(["configs/cube_grasp.yaml", "configs/handa.yaml"])
    act = cfg["task"]["action"]
    check("M11 configs/handa.yaml 打开 hand_abs 且 scale=0.7",
          bool(act.get("hand_abs")) is True and abs(float(act.get("hand_abs_scale", 0)) - 0.7) < 1e-12,
          "%s" % (act,))


def m12():
    """M12 手臂绝对目标动作（arm_abs / arm_abs_scale）"""
    env = make_env()
    t = env.task
    env.reset()
    check("M12 默认 arm_abs=False", t.arm_abs is False)

    env2 = make_env({"task": {"action": {"arm_abs": True, "arm_abs_scale": 0.10}}})
    t2 = env2.task
    env2.reset()
    check("M12 arm_abs=True 生效", t2.arm_abs is True)
    check("M12 arm_ref 形状 (6,) 且在指令范围内",
          t2.arm_ref is not None and t2.arm_ref.shape == (6,)
          and bool(np.all(t2.arm_ref >= t2.cmd_lows[:6] - 1e-12))
          and bool(np.all(t2.arm_ref <= t2.cmd_highs[:6] + 1e-12)),
          "%s" % (None if t2.arm_ref is None else t2.arm_ref.round(3),))
    z = np.zeros(env2.act_dim)
    t2._ema = None
    g0 = t2.compute_ctrl(z)
    check("M12 a=0 时臂目标 == arm_ref（保持位姿）",
          float(np.abs(g0[:6] - t2.arm_ref).max()) < 1e-12,
          "max=%.2e" % float(np.abs(g0[:6] - t2.arm_ref).max()))
    a2 = np.zeros(env2.act_dim); a2[:6] = 0.5
    t2._ema = None
    g1 = t2.compute_ctrl(a2)
    wa = np.clip(t2.arm_ref + 0.10 * 0.5, t2.cmd_lows[:6], t2.cmd_highs[:6])
    check("M12 臂目标 = arm_ref + arm_abs_scale*a",
          float(np.abs(g1[:6] - wa).max()) < 1e-12, "max=%.2e" % float(np.abs(g1[:6] - wa).max()))
    q2 = t2.joint_pos()
    wh = np.clip(q2[6:] + t2.hand_scale * a2[6:], t2.cmd_lows[6:], t2.cmd_highs[6:])
    check("M12 只开 arm_abs 时手仍增量式",
          float(np.abs(g1[6:] - wh).max()) < 1e-12, "max=%.2e" % float(np.abs(g1[6:] - wh).max()))

    # 关键性质：常值动作下臂目标不随实测 q 漂移（增量式会跟着下沉）
    env2.reset()
    t2 = env2.task
    tgt = np.zeros(env2.act_dim); tgt[:6] = 1.0
    hist = []
    for _ in range(40):
        out = env2.step(tgt)
        hist.append(env2.task.ctrl_goal[:6].copy())
        if bool(out[2]) or bool(out[3]):
            break
    hist = np.array(hist)
    check("M12 常值动作下臂目标不漂移（后 10 步 std < 1e-6）",
          float(hist[-10:].std(axis=0).max()) < 1e-6, "std=%.2e" % float(hist[-10:].std(axis=0).max()))
    wa2 = np.clip(t2.arm_ref + 0.10 * 1.0, t2.cmd_lows[:6], t2.cmd_highs[:6])
    check("M12 %d 步后臂目标收敛到 arm_ref+0.1" % len(hist),
          float(np.abs(hist[-1] - wa2).max()) < 1e-3,
          "max=%.2e" % float(np.abs(hist[-1] - wa2).max()))

    # demo 分支：arm_ref 必须跟着示范帧走
    env3 = make_env({"task": {"action": {"arm_abs": True},
                              "reset": {"demo_frames": "archive/demo_bc/data/bc_pipe50h.npz",
                                        "demo_init_prob": 1.0}}})
    t3 = env3.task
    env3.reset()
    zz = np.load("archive/demo_bc/data/bc_pipe50h.npz")
    dd = np.abs(zz["qpos"] - env3.data.qpos[None, :]).max(axis=1)
    i3 = int(np.argmin(dd))
    want3 = np.clip(zz["ema"][i3][:6], t3.cmd_lows[:6], t3.cmd_highs[:6])
    check("M12 demo 开局后 arm_ref == 示范帧 ema 臂部",
          float(np.abs(t3.arm_ref - want3).max()) < 1e-12,
          "max=%.2e" % float(np.abs(t3.arm_ref - want3).max()))

    # 未 reset 必须显式报错
    env5 = make_env({"task": {"action": {"arm_abs": True}}})
    raised = False
    try:
        env5.task.compute_ctrl(np.zeros(env5.act_dim))
    except RuntimeError:
        raised = True
    check("M12 arm_abs 未 reset 时 compute_ctrl 抛 RuntimeError", raised)

    # 配置单源
    from src.utils.config import load_configs
    cfg = load_configs(["configs/cube_grasp.yaml", "configs/allabs.yaml"])
    act = cfg["task"]["action"]
    check("M12 configs/allabs.yaml 打开 arm_abs + hand_abs",
          bool(act.get("arm_abs")) is True and bool(act.get("hand_abs")) is True,
          "%s" % (act,))


# ---------------- M13：r_contact 只认侧向（接触面门）
def m13():
    env = make_env(); env.reset(); t = env.task
    check("M13 默认 contact_side_only=False", t.contact_side_only is False)

    env2 = make_env({"task": {"reward": {"contact_side_only": True}}}); env2.reset(); t2 = env2.task
    check("M13 overlay 打开 contact_side_only", t2.contact_side_only is True)

    def contact_of(t_, env_, tip_val, n_side, pen):
        t_.contact_tip[:] = tip_val
        t_.contact_distal[:] = tip_val
        t_.contact_mid[:] = 0.0
        t_.pen_tip[:] = pen if tip_val else 0.0
        t_.pen_distal[:] = 0.0
        t_.pen_mid[:] = 0.0
        t_.side_normal[:] = n_side
        t_.side_pen[:] = np.where(np.any(n_side, axis=1), pen, 0.0)
        mujoco.mj_forward(env_.model, env_.data)
        _, terms = t_.compute_reward(np.zeros(env_.act_dim), np.zeros(env_.act_dim), False)
        return float(terms["contact"])

    n_side = np.zeros((5, 3)); n_side[:3] = (1.0, 0.0, 0.0)
    c_side = contact_of(t2, env2, 0.0, n_side, 2e-4)
    want_side = t2._c("r_contact_coeff") * (0.6 * 3 + 0.1 * min(1.0, 6e-4 / 0.005))
    check("M13 侧向 3 指 → contact = 0.5*(0.6*3 + 0.1*strength)",
          abs(c_side - want_side) < 1e-9, "%.6f vs %.6f" % (c_side, want_side))

    c_top = contact_of(t2, env2, 1.0, np.zeros((5, 3)), 1e-3)
    check("M13 只压顶（side_normal=0）→ contact = 0", abs(c_top) < 1e-12, "%.6f" % c_top)

    c_top_off = contact_of(t, env, 1.0, np.zeros((5, 3)), 1e-3)
    want_off = t._c("r_contact_coeff") * 3.0
    check("M13 关掉门时压顶仍 = coeff*3.0（历史口径）", abs(c_top_off - want_off) < 1e-9,
          "%.6f vs %.6f" % (c_top_off, want_off))

    # _note_contact 的面判定：|n_z|>=0.6 不算侧向，即使穿透更深
    t3 = make_env({"task": {"reward": {"contact_side_only": True}}}).task
    t3.side_normal[:] = 0.0; t3.side_pen[:] = 0.0
    depth = np.full(5, -1.0); side_depth = np.full(5, -1.0)
    t3._note_contact(0, 0, 5e-4, np.array([0.0, 0.0, 1.0]), depth, side_depth)
    check("M13 _note_contact 顶面法线不写侧向缓存", float(np.linalg.norm(t3.side_normal[0])) < 1e-12)
    t3._note_contact(0, 0, 2e-4, np.array([0.98, 0.0, 0.199]), depth, side_depth)
    check("M13 _note_contact |n_z|=0.199 写侧向缓存", abs(float(t3.side_pen[0]) - 2e-4) < 1e-15,
          "%.2e" % float(t3.side_pen[0]))

    from src.utils.config import load_configs
    cc = load_configs(["configs/cube_grasp.yaml", "configs/noup2side.yaml"])
    check("M13 configs/noup2side.yaml 单源（side_only + grip + hand_abs + up=0）",
          bool(cc["task"]["reward"].get("contact_side_only")) is True
          and list(cc["task"]["reward"]["r_grip_coeff"]) == [1.0, 1.0, 1.0]
          and bool(cc["task"]["action"].get("hand_abs")) is True
          and list(cc["task"]["reward"]["r_goal_height_up"]) == [0.0, 0.0, 0.0])


# ---------------- M14：侧向接触按接触点高度打折（grip_side_deep）
def m14():
    env = make_env(); env.reset(); t = env.task
    check("M14 默认 grip_side_deep=False", t.grip_side_deep is False)

    env2 = make_env({"task": {"reward": {"grip_side_deep": True}}}); env2.reset(); t2 = env2.task
    check("M14 overlay 打开 grip_side_deep", t2.grip_side_deep is True)

    n = np.zeros((5, 3)); n[0] = (1.0, 0.0, 0.0)
    p = np.full(5, 5e-4)
    z_top = np.full(5, t.cube_half)
    z_mid = np.zeros(5)
    z_half = np.full(5, t.cube_half * 0.5)

    g_plain = t.grip_term(n, p)
    g_zoff = t.grip_term(n, p, None)
    check("M14 zs=None 与不传 zs 逐位相同", abs(g_plain - g_zoff) < 1e-15,
          "%.6f vs %.6f" % (g_plain, g_zoff))
    check("M14 单指满穿透 -> 0.15", abs(g_plain - 0.15) < 1e-12, "%.6f" % g_plain)

    g_top = t.grip_term(n, p, z_top)
    check("M14 顶棱接触（rel_z=+half）权重为 0", abs(g_top) < 1e-12, "%.6f" % g_top)
    g_half = t.grip_term(n, p, z_half)
    check("M14 rel_z=half/2 -> 权重 0.5 -> 0.075", abs(g_half - 0.075) < 1e-12, "%.6f" % g_half)
    g_mid = t.grip_term(n, p, z_mid)
    check("M14 rel_z=0 -> 权重 1 -> 0.15", abs(g_mid - 0.15) < 1e-12, "%.6f" % g_mid)
    z_below = np.full(5, -t.cube_half)
    check("M14 rel_z 低于中线 -> 权重饱和 1（不超 0.15）",
          abs(t.grip_term(n, p, z_below) - 0.15) < 1e-12, "%.6f" % t.grip_term(n, p, z_below))

    n2 = np.zeros((5, 3)); n2[0] = (1.0, 0.0, 0.0); n2[1] = (-1.0, 0.0, 0.0)
    check("M14 对向两指（zs=0）-> 0.15*2 + 1.0 = 1.30",
          abs(t.grip_term(n2, p, np.zeros(5)) - 1.30) < 1e-9,
          "%.6f" % t.grip_term(n2, p, np.zeros(5)))
    check("M14 对向两指但都在顶棱 -> 0",
          abs(t.grip_term(n2, p, np.full(5, t.cube_half))) < 1e-12)

    t3 = make_env({"task": {"reward": {"grip_side_deep": True}}}).task
    t3.side_normal[:] = 0.0; t3.side_pen[:] = 0.0; t3.side_z[:] = 0.0
    depth = np.full(5, -1.0); side_depth = np.full(5, -1.0)
    t3._note_contact(0, 0, 2e-4, np.array([0.99, 0.0, 0.14]), depth, side_depth, 0.012)
    check("M14 _note_contact 记录侧向接触的 rel_z", abs(float(t3.side_z[0]) - 0.012) < 1e-12,
          "%.4f" % float(t3.side_z[0]))
    t3._note_contact(1, 0, 5e-4, np.array([0.0, 0.0, 1.0]), depth, side_depth, 0.030)
    check("M14 _note_contact 顶面接触不写 side_z", abs(float(t3.side_z[1])) < 1e-12)

    env4 = make_env({"task": {"reward": {"grip_side_deep": True, "r_grip_coeff": [1.0, 1.0, 1.0]}}}); env4.reset(); t4 = env4.task
    t4.side_normal[:] = 0.0; t4.side_pen[:] = 0.0; t4.side_z[:] = 0.0
    t4.side_normal[0] = (1.0, 0.0, 0.0); t4.side_pen[0] = 5e-4; t4.side_z[0] = t4.cube_half
    mujoco.mj_forward(env4.model, env4.data)
    _, terms4 = t4.compute_reward(np.zeros(env4.act_dim), np.zeros(env4.act_dim), False)
    want4 = t4._c("r_grip_coeff") * t4.grip_term(t4.side_normal, t4.side_pen, t4.side_z)
    check("M14 compute_reward 用 side_z 加权", abs(float(terms4["grip"]) - want4) < 1e-12,
          "%.6f vs %.6f" % (float(terms4["grip"]), want4))
    check("M14 顶棱接触时 grip 项为 0", abs(float(terms4["grip"])) < 1e-12,
          "%.6f" % float(terms4["grip"]))

    from src.utils.config import load_configs
    cc = load_configs(["configs/cube_grasp.yaml", "configs/noup2side2.yaml"])
    check("M14 configs/noup2side2.yaml 单源（side_only + grip_side_deep + grip + hand_abs + up=0）",
          bool(cc["task"]["reward"].get("contact_side_only")) is True
          and bool(cc["task"]["reward"].get("grip_side_deep")) is True
          and list(cc["task"]["reward"]["r_grip_coeff"]) == [1.0, 1.0, 1.0]
          and bool(cc["task"]["action"].get("hand_abs")) is True
          and list(cc["task"]["reward"]["r_goal_height_up"]) == [0.0, 0.0, 0.0])


def m15():
    env = make_env(); env.reset(); t = env.task
    check("M15 默认 grip_side_dot == GRIP_SIDE_DOT(0.6)",
          abs(float(t.grip_side_dot) - float(t.GRIP_SIDE_DOT)) < 1e-12, "%.3f" % t.grip_side_dot)

    env2 = make_env({"task": {"reward": {"grip_side_dot": 0.2}}}); env2.reset(); t2 = env2.task
    check("M15 overlay grip_side_dot=0.2 生效", abs(float(t2.grip_side_dot) - 0.2) < 1e-12,
          "%.3f" % t2.grip_side_dot)

    # 法线 (0.9, 0.1, 0.4)：|n_z|/|n| = 0.406 —— 0.6 口径算侧向，0.2 口径不算
    n = np.zeros((5, 3)); n[0] = (0.9, 0.1, 0.4); n /= np.linalg.norm(n[0])
    pen = np.zeros(5); pen[0] = 5e-4
    g6 = t.grip_term(n, pen)
    g2 = t2.grip_term(n, pen)
    check("M15 斜压上棱接触在 0.6 口径下计分", g6 > 0.149, "%.4f" % g6)
    check("M15 同一接触在 0.2 口径下不计分", abs(g2) < 1e-12, "%.6f" % g2)

    depth = np.full(5, -1.0); side_depth = np.full(5, -1.0)
    t.side_normal[:] = 0.0; t.side_pen[:] = 0.0
    t._note_contact(0, 0, 5e-4, n[0], depth, side_depth)
    check("M15 _note_contact(0.6) 记录斜向接触", float(t.side_pen[0]) > 0)
    t2.side_normal[:] = 0.0; t2.side_pen[:] = 0.0
    side_depth2 = np.full(5, -1.0)
    t2._note_contact(0, 0, 5e-4, n[0], np.full(5, -1.0), side_depth2)
    check("M15 _note_contact(0.2) 忽略斜向接触", abs(float(t2.side_pen[0])) < 1e-12)

    env3 = make_env({"task": {"reward": {"contact_side_only": True, "grip_side_dot": 0.2,
                                        "r_grip_coeff": [1.0, 1.0, 1.0]}}}); env3.reset(); t3 = env3.task
    t3.side_normal[:] = 0.0; t3.side_pen[:] = 0.0
    mujoco.mj_forward(env3.model, env3.data)
    _, terms3 = t3.compute_reward(np.zeros(env3.act_dim), np.zeros(env3.act_dim), False)
    check("M15 contact_side_only：无侧向缓存时 contact=0（斜压接触已被 _note_contact 挡掉）",
          abs(float(terms3["contact"])) < 1e-12, "%.6f" % float(terms3["contact"]))
    t3.side_normal[0] = (1.0, 0.0, 0.0)
    mujoco.mj_forward(env3.model, env3.data)
    _, terms3b = t3.compute_reward(np.zeros(env3.act_dim), np.zeros(env3.act_dim), False)
    check("M15 contact_side_only + dot0.2：水平接触仍计 contact", float(terms3b["contact"]) > 0.5,
          "%.4f" % float(terms3b["contact"]))

    from src.utils.config import load_configs
    cc = load_configs(["configs/cube_grasp.yaml", "configs/noup2side3.yaml"])
    check("M15 configs/noup2side3.yaml 单源（dot0.2 + side_only + grip + hand_abs + up=0）",
          abs(float(cc["task"]["reward"]["grip_side_dot"]) - 0.2) < 1e-12
          and bool(cc["task"]["reward"].get("contact_side_only")) is True
          and not bool(cc["task"]["reward"].get("grip_side_deep"))
          and list(cc["task"]["reward"]["r_grip_coeff"]) == [1.0, 1.0, 1.0]
          and bool(cc["task"]["action"].get("hand_abs")) is True
          and list(cc["task"]["reward"]["r_goal_height_up"]) == [0.0, 0.0, 0.0])



def m16():
    env = make_env(); env.reset(); t = env.task
    check("M16 默认 goal_quat_yaw_free=False", t.goal_quat_yaw_free is False)

    env2 = make_env({"task": {"goal": {"yaw_free": True}}}); env2.reset(); t2 = env2.task
    check("M16 overlay yaw_free=true 生效", t2.goal_quat_yaw_free is True)

    q_goal = t2.goal_quat
    # 绕世界 z 转 90 度：手掌轴（局部 z 的世界朝向）不变 ⇒ yaw_free 判 0
    hz = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    q_yaw = np.array([
        hz[0] * q_goal[0] - hz[1] * q_goal[1] - hz[2] * q_goal[2] - hz[3] * q_goal[3],
        hz[0] * q_goal[1] + hz[1] * q_goal[0] + hz[2] * q_goal[3] - hz[3] * q_goal[2],
        hz[0] * q_goal[2] - hz[1] * q_goal[3] + hz[2] * q_goal[0] + hz[3] * q_goal[1],
        hz[0] * q_goal[3] + hz[1] * q_goal[2] - hz[2] * q_goal[1] + hz[3] * q_goal[0],
    ])
    za = t2._quat_rot(q_yaw, np.array([0.0, 0.0, 1.0]))
    zg = t2._quat_rot(q_goal, np.array([0.0, 0.0, 1.0]))
    tilt_a = float(np.arccos(np.clip(abs(za[2]) / np.linalg.norm(za), 0.0, 1.0)))
    tilt_g = float(np.arccos(np.clip(abs(zg[2]) / np.linalg.norm(zg), 0.0, 1.0)))
    qd = float(np.clip(abs(np.dot(q_yaw, q_goal)), 0.0, 1.0))
    ang_full = 2.0 * float(np.arccos(qd))
    check("M16 yaw 旋转后倾角不变（yaw_free 判 0）", abs(tilt_a - tilt_g) < 1e-6, "%.2e" % abs(tilt_a - tilt_g))
    check("M16 同一姿态完整 quat 口径夹角 > 1.0 rad", ang_full > 1.0, "%.3f" % ang_full)
    check("M16 _quat_rot 单位四元数不改变向量",
          float(np.max(np.abs(t2._quat_rot(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.3, -0.2, 0.7])) - np.array([0.3, -0.2, 0.7])))) < 1e-12)
    check("M16 _quat_rot 保持长度", abs(float(np.linalg.norm(t2._quat_rot(q_goal, np.array([0.0, 0.0, 1.0])))) - 1.0) < 1e-12)

    from src.utils.config import load_configs
    cc = load_configs(["configs/cube_grasp.yaml", "configs/noup2side4.yaml"])
    check("M16 configs/noup2side4.yaml 单源（yaw_free + dot0.2 + side_only + grip + hand_abs + up=0）",
          bool(cc["task"]["goal"].get("yaw_free")) is True
          and abs(float(cc["task"]["reward"]["grip_side_dot"]) - 0.2) < 1e-12
          and bool(cc["task"]["reward"].get("contact_side_only")) is True
          and list(cc["task"]["reward"]["r_grip_coeff"]) == [1.0, 1.0, 1.0]
          and bool(cc["task"]["action"].get("hand_abs")) is True
          and list(cc["task"]["reward"]["r_goal_height_up"]) == [0.0, 0.0, 0.0])

def m17():
    env = make_env(); env.reset(); t = env.task
    check("M17 默认 goal_quat_free=False", t.goal_quat_free is False)

    env2 = make_env({"task": {"goal": {"quat_free": True}}}); env2.reset(); t2 = env2.task
    check("M17 overlay quat_free=true 生效", t2.goal_quat_free is True)

    def goal_term(env_, t_, q):
        qq = np.array(q, dtype=np.float64)
        t_.goal_quat = qq / np.linalg.norm(qq)
        mujoco.mj_forward(env_.model, env_.data)
        t_._refresh_contacts()
        _, terms_ = t_.compute_reward(np.zeros(env_.act_dim), np.zeros(env_.act_dim), False)
        return float(terms_["goal"])

    q_far = [0.0, 1.0, 0.0, 0.0]   # 与 goal 差 180°（绕 x）
    g_free_same = goal_term(env2, t2, t2.goal_quat.tolist())
    g_free_far = goal_term(env2, t2, q_far)
    check("M17 quat_free 时 goal 项与 goal_quat 无关（姿态罚已关）",
          abs(g_free_same - g_free_far) < 1e-12, "%.2e" % abs(g_free_same - g_free_far))

    g_std_same = goal_term(env, t, t.goal_quat.tolist())
    g_std_far = goal_term(env, t, q_far)
    check("M17 默认口径下替换 goal_quat 会改变 goal 项（说明罚还在）",
          abs(g_std_same - g_std_far) > 1e-4, "%.4f -> %.4f" % (g_std_same, g_std_far))

    from src.utils.config import load_configs
    cc = load_configs(["configs/cube_grasp.yaml", "configs/noup2side5.yaml"])
    check("M17 configs/noup2side5.yaml 单源（quat_free + dot0.2 + side_only + grip + hand_abs + up=0）",
          bool(cc["task"]["goal"].get("quat_free")) is True
          and abs(float(cc["task"]["reward"]["grip_side_dot"]) - 0.2) < 1e-12
          and bool(cc["task"]["reward"].get("contact_side_only")) is True
          and list(cc["task"]["reward"]["r_grip_coeff"]) == [1.0, 1.0, 1.0]
          and bool(cc["task"]["action"].get("hand_abs")) is True
          and list(cc["task"]["reward"]["r_goal_height_up"]) == [0.0, 0.0, 0.0])

def m18():
    env = make_env(); env.reset(); t = env.task
    check("M18 默认 lift_grip_gate=False", t.lift_grip_gate is False)
    check("M18 默认门恒 1.0", t._lift_gate(0.0) == 1.0 and t._lift_gate(1.3) == 1.0)

    env2 = make_env({"task": {"reward": {"lift_grip_gate": True, "lift_grip_full": 0.6}}})
    env2.reset(); t2 = env2.task
    check("M18 overlay 开关生效", t2.lift_grip_gate is True and abs(t2.lift_grip_full - 0.6) < 1e-12)
    gv = [t2._lift_gate(v) for v in (0.0, 0.3, 0.6, 1.3)]
    check("M18 门=clip(grip/0.6,0,1)（0/0.5/1/1）",
          gv[0] == 0.0 and abs(gv[1] - 0.5) < 1e-12 and gv[2] == 1.0 and gv[3] == 1.0, str(gv))

    act = np.zeros(env2.act_dim)

    def terms_with(grip_val, patch_lift=None):
        t2.grip_term = lambda *a, **k: float(grip_val)
        if patch_lift is not None:
            t2.lift_term = lambda *a, **k: float(patch_lift)
        mujoco.mj_forward(env2.model, env2.data)
        t2._refresh_contacts()
        return t2.compute_reward(act, act, False)[1]

    l_no = float(terms_with(0.0)["lift"])
    l_hi = float(terms_with(1.3)["lift"])
    check("M18 负 lift 不被门打折（贴地罚与夹不夹无关）", abs(l_no - l_hi) < 1e-12,
          "%.6f vs %.6f" % (l_no, l_hi))

    calls = [0]
    def gcounter(*a, **k):
        calls[0] += 1
        return 1.3
    t2.grip_term = gcounter
    t2.lift_term = lambda *a, **k: 1.0
    terms = t2.compute_reward(act, act, False)[1]
    c_lift = t2._c("r_lift_coeff")
    check("M18 gate 打开时 coeff=0 也会算 raw grip（门需要）", calls[0] >= 1)
    check("M18 正 lift 被门缩放（grip1.3 -> 满额）", abs(float(terms["lift"]) - c_lift) < 1e-12,
          "%.6f vs %.6f" % (float(terms["lift"]), c_lift))

    t2.grip_term = lambda *a, **k: 0.3
    terms = t2.compute_reward(act, act, False)[1]
    check("M18 正 lift 半门（grip0.3 -> 0.5 倍）", abs(float(terms["lift"]) - 0.5 * c_lift) < 1e-12,
          "%.6f vs %.6f" % (float(terms["lift"]), 0.5 * c_lift))

    t2.grip_term = lambda *a, **k: 0.0
    terms = t2.compute_reward(act, act, False)[1]
    check("M18 夹不住时正 lift 归零", abs(float(terms["lift"])) < 1e-12, "%.6f" % float(terms["lift"]))

    from src.utils.config import load_configs
    ca = load_configs(["configs/cube_grasp.yaml", "configs/grip_a.yaml"])
    ra = ca["task"]["reward"]
    check("M18 grip_a 单源（grip2.0/lift0/air0/12.5g/6M）",
          list(ra["r_grip_coeff"]) == [2.0, 2.0, 2.0]
          and list(ra["r_lift_coeff"]) == [0.0, 0.0, 0.0]
          and list(ra["r_airborne_coeff"]) == [0.0, 0.0, 0.0]
          and [s["mass_scale"] for s in ca["stages"]] == [0.25, 0.25, 0.25]
          and int(ca["train"]["total_steps"]) == 6000000)
    cb = load_configs(["configs/cube_grasp.yaml", "configs/grip_b.yaml"])
    rb = cb["task"]["reward"]
    check("M18 grip_b 单源（gate true/0.6、lift2/air4、12.5-25-50g）",
          bool(rb.get("lift_grip_gate")) is True
          and abs(float(rb.get("lift_grip_full")) - 0.6) < 1e-12
          and list(rb["r_lift_coeff"]) == [2.0, 2.0, 2.0]
          and list(rb["r_airborne_coeff"]) == [4.0, 4.0, 4.0]
          and [s["frac"] for s in cb["stages"]] == [0.55, 0.80, 1.0]
          and [s["mass_scale"] for s in cb["stages"]] == [0.25, 0.5, 1.0])

def m19():
    env = make_env(); env.reset(); t = env.task
    check("M19 默认 lift_grip_latch=False", t.lift_grip_latch is False)
    check("M19 默认记忆门恒 1.0", t._lift_gate(0.0) == 1.0 and t._lift_gate(1.3) == 1.0)

    over = {"task": {"reward": {"lift_grip_gate": True, "lift_grip_full": 0.6, "lift_grip_latch": True}}}
    env2 = make_env(over); env2.reset(); t2 = env2.task
    g1 = t2._lift_gate(0.3); g2 = t2._lift_gate(0.0)
    check("M19 记忆门记住峰值（0.3 -> 0.5，掉到 0 仍 0.5）",
          abs(g1 - 0.5) < 1e-12 and abs(g2 - 0.5) < 1e-12, "%.6f %.6f" % (g1, g2))
    g3 = t2._lift_gate(0.9); g4 = t2._lift_gate(0.0)
    check("M19 记忆门封顶 1.0 后保持", g3 == 1.0 and g4 == 1.0, "%.6f %.6f" % (g3, g4))
    env2.reset()
    check("M19 reset 按回合清零", abs(t2._gate_mem) < 1e-12 and abs(t2._lift_gate(0.0)) < 1e-12)

    env3 = make_env({"task": {"reward": {"lift_grip_gate": True, "lift_grip_full": 0.6}}})
    env3.reset(); t3 = env3.task
    g5 = t3._lift_gate(0.3); g6 = t3._lift_gate(0.0)
    check("M19 未开记忆时门只看当步", abs(g5 - 0.5) < 1e-12 and g6 == 0.0, "%.6f %.6f" % (g5, g6))

    from src.utils.config import load_configs
    cb = load_configs(["configs/cube_grasp.yaml", "configs/grip_b.yaml"])
    check("M19 grip_b 单源打开记忆门", bool(cb["task"]["reward"].get("lift_grip_latch")) is True)


def m20():
    env = make_env(); env.reset(); t = env.task
    check("M20 默认 r_shape_coeff=0", float(t._c("r_shape_coeff")) == 0.0)
    orig = t.shape_term
    def boom(*a, **k):
        raise AssertionError("shape_term called with coeff 0")
    t.shape_term = boom
    _, terms = t.compute_reward(np.zeros(26), np.zeros(26), False)
    t.shape_term = orig
    check("M20 默认不调用 shape_term 且 terms=0", "shape" in terms and terms["shape"] == 0.0)
    check("M20 terms 键顺序 = reward_names", list(terms.keys()) == list(t.reward_names))
    rs = [v for k, v in sorted(terms.items()) if k != "shape"]
    exp_r = float(np.clip(sum(terms.values()) * t.step_coeff, -20.0, 20.0))
    r_again, _ = t.compute_reward(np.zeros(26), np.zeros(26), False)
    check("M20 默认路径 reward = clip(sum(terms)*step_coeff)", abs(r_again - exp_r) < 1e-12)
    BASE_REWARD = {1: -0.35153401616009305, 2: -0.26122920225433033, 3: -0.10901264068444423}
    base_ok = []
    for _st in (1, 2, 3):
        t._stage_idx = _st - 1
        _r, _terms = t.compute_reward(np.zeros(26), np.zeros(26), False)
        base_ok.append(abs(_r - BASE_REWARD[_st]) < 1e-12 and _terms["shape"] == 0.0)
    t._stage_idx = 0
    check("M20 默认路径三档 reward 逐位 baseline", all(base_ok))

    mu = t.SHAPE_POSE_MEAN.copy(); p = np.zeros(3); R = np.eye(3)
    half = float(t.cube_half)
    M5 = np.ones(5, dtype=bool)
    ideal = np.array([[half, 0, 0], [-half, 0, 0], [0, half, 0], [0, -half, 0], [0, half, 0]], dtype=float)
    tip, cov, pose, gate, raw = t.shape_term(ideal, p, R, mu, M5)
    check("M20 四面中带+5 指接触=满分 1.4",
          abs(tip - 1) < 1e-9 and abs(cov - 1) < 1e-9 and abs(pose - 1) < 1e-9
          and gate == 1.0 and abs(raw - 1.4) < 1e-9,
          "tip %.4f cov %.4f pose %.4f gate %.2f raw %.4f" % (tip, cov, pose, gate, raw))
    g0 = t.shape_term(ideal, p, R, mu, np.zeros(5, dtype=bool))[3]
    m1 = np.zeros(5, dtype=bool); m1[0] = True
    m2 = m1.copy(); m2[1] = True
    g1 = t.shape_term(ideal, p, R, mu, m1)[3]; g2 = t.shape_term(ideal, p, R, mu, m2)[3]
    check("M20 接触门 0/0.5/1", g0 == 0.0 and abs(g1 - 0.5) < 1e-12 and g2 == 1.0)
    same_face0 = np.array([[half, 0, 0]] * 5, dtype=float)
    r1 = t.shape_term(same_face0, p, R, mu, m1)[4]
    r2 = t.shape_term(same_face0, p, R, mu, m2)[4]
    check("M20 raw(1 指) = 0.5*raw(2 指)", abs(r1 - 0.5 * r2) < 1e-12, "%.6f vs %.6f" % (r1, 0.5 * r2))
    check("M20 无侧向接触时贴面+示范姿态也 0 分",
          t.shape_term(ideal, p, R, mu, np.zeros(5, dtype=bool))[4] == 0.0)

    # B1：cover 只数真正接触的指尖（mask=False 的指尖不许计数）
    tips_face = np.array([[half, 0, 0], [half, 0, 0], [-half, 0, 0], [0, half, 0], [0, -half, 0]], dtype=float)
    mA = np.array([True, True, False, False, False])
    cA = t.shape_term(tips_face, p, R, mu, mA)[1]
    cB = t.shape_term(tips_face, p, R, mu, M5)[1]
    check("M20 cover 只数 side_mask=True 的指尖", cA == 0.0 and abs(cB - 1.0) < 1e-12,
          "mask2faces %.3f all5 %.3f" % (cA, cB))

    # B2：pose 与 tip 耦合，中心/顶面上空不再白拿
    center = np.zeros((5, 3)); m2c = np.array([True, True, False, False, False])
    raw_c = t.shape_term(center, p, R, mu, m2c)[4]
    check("M20 指尖在方块中心+示范姿态 raw<0.01", raw_c < 0.01, "raw %.6f" % raw_c)
    above = np.array([[0.0, 0.0, half + 0.05]] * 5)
    raw_a = t.shape_term(above, p, R, mu, m2c)[4]
    check("M20 顶面上空 5cm+示范姿态 raw<0.01", raw_a < 0.01, "raw %.6f" % raw_a)
    # B2/B3：锁 pose 公式（逐关节高斯均值）、sigma 与 mean（变异体实测原来 20/20 全 PASS）
    POSE_MEAN_REF = np.array([0.62, -1.10, 1.32, 0.80, 1.49, -0.35, 1.90, 0.74,
                              1.43, -0.18, 1.63, 0.78, 1.30, 0.00, 1.69, 0.77,
                              1.50, 0.53, 0.99, 0.68])
    check("M20 pose 常量锁定（mean/sigma/逐关节口径）",
          np.allclose(t.SHAPE_POSE_MEAN, POSE_MEAN_REF) and abs(t.SHAPE_POSE_SIGMA - 0.45) < 1e-15)
    q_ref = POSE_MEAN_REF.copy(); q_ref[0] += 0.45
    pose_ref = float(np.mean(np.exp(-0.5 * ((q_ref - POSE_MEAN_REF) / 0.45) ** 2)))
    pose_got = t.shape_term(ideal, p, R, q_ref, M5)[2]
    check("M20 pose=逐关节高斯均值（非全局 L2）", abs(pose_got - pose_ref) < 1e-12,
          "%.9f vs %.9f" % (pose_got, pose_ref))

    # 近贴容差边界：4.9mm 计入 cover，5.1mm 不计入
    def two_faces(gap):
        arr = np.array([[half + gap, 0, 0], [-half - gap, 0, 0], [3.0, 0, 0], [3.0, 0, 0], [3.0, 0, 0]], dtype=float)
        return arr
    c49 = t.shape_term(two_faces(0.0049), p, R, mu, M5)[1]
    c51 = t.shape_term(two_faces(0.0051), p, R, mu, M5)[1]
    check("M20 近贴边界 4.9mm cover=1/3 / 5.1mm=0", abs(c49 - 1.0 / 3.0) < 1e-12 and c51 == 0.0,
          "4.9mm %.3f 5.1mm %.3f" % (c49, c51))
    tips3 = np.array([[half + 0.003, 0, 0], [10.0, 0, 0], [10.0, 0, 0], [10.0, 0, 0], [10.0, 0, 0]], dtype=float)
    tip3 = t.shape_term(tips3, p, R, mu, M5)[0]
    check("M20 tip sigma：3mm 指尖=exp(-(3/12)^2)", abs(tip3 - np.exp(-0.0625) / 5.0) < 1e-9,
          "%.6f vs %.6f" % (tip3, np.exp(-0.0625) / 5.0))

    # 权重分量隔离
    q_far = mu + 10.0
    same_face = np.array([[half, 0, 0]] * 5, dtype=float)
    raw_tip = t.shape_term(same_face, p, R, q_far, M5)[4]
    check("M20 权重 0.6：同面贴满+pose≈0 -> raw=0.6", abs(raw_tip - 0.6) < 1e-12, "%.6f" % raw_tip)
    mixed = np.array([[half, 0, 0], [-half, 0, 0], [3.0, 0, 0], [3.0, 0, 0], [3.0, 0, 0]], dtype=float)
    raw_mix = t.shape_term(mixed, p, R, q_far, M5)[4]
    check("M20 权重 0.5：2 面 0.4*0.6+1/3*0.5=0.40667",
          abs(raw_mix - (0.6 * 0.4 + 0.5 / 3.0)) < 1e-12, "%.6f" % raw_mix)
    # cover 契约锁：不同侧面数 (n-1)/3；同面 0、两面 1/3（count/5 变异体会被这两条抓住）
    c_same = t.shape_term(np.array([[half, 0, 0]] * 5), p, R, mu, M5)[1]
    c_two = t.shape_term(np.array([[half, 0, 0], [-half, 0, 0], [half, 0, 0], [half, 0, 0], [-half, 0, 0]]), p, R, mu, M5)[1]
    check("M20 cover=不同侧面数：同面 0 / 两面 1/3", c_same == 0.0 and abs(c_two - 1.0 / 3.0) < 1e-12,
          "same %.3f two %.3f" % (c_same, c_two))

    ax = np.array([0.3, 0.2, 0.85]); ax = ax / np.linalg.norm(ax)
    ang = 0.7
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    Rr = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
    ok = (ideal @ Rr.T)
    bad = (ideal @ Rr)
    shift = np.array([0.5, -0.2, 0.3])
    raw_ok = t.shape_term(ok, p, Rr, mu, M5)[4]
    raw_sh = t.shape_term(ok + shift, p + shift, Rr, mu, M5)[4]
    raw_bad = t.shape_term(bad, p, Rr, mu, M5)[4]
    check("M20 任意轴旋转+平移=1.4；转置构造被抓", abs(raw_ok - 1.4) < 1e-9 and abs(raw_sh - 1.4) < 1e-9 and abs(raw_bad - 1.4) > 1e-6,
          "ok %.3f shift %.3f transpose %.3f" % (raw_ok, raw_sh, raw_bad))
    try:
        t.shape_term(ideal, p, R, mu, np.ones(4, dtype=bool))
        bad_mask = False
    except ValueError:
        bad_mask = True
    check("M20 side_mask 必须 5 维", bad_mask)

    cb = load_configs(["configs/cube_grasp.yaml", "configs/grip_b.yaml", "configs/shape2.yaml"])
    check("M20 三源单源（shape 2.0 / 36M / latch 保留）",
          list(cb["task"]["reward"]["r_shape_coeff"]) == [2.0, 2.0, 2.0]
          and int(cb["train"]["total_steps"]) == 36000000
          and bool(cb["task"]["reward"]["lift_grip_latch"]) is True)
    env2 = make_env({"task": {"reward": {"r_shape_coeff": [2.0, 2.0, 2.0]}}}); env2.reset(); t2 = env2.task
    got = {}
    def recorder(tips, cube_p, cube_R, q_hand, side_mask):
        got["mask"] = np.asarray(side_mask, dtype=bool).copy()
        return (0.5, 0.25, 0.75, 1.0, 1.25)
    t2.side_normal = np.zeros((5, 3))
    for i in (0, 2, 4):
        t2.side_normal[i] = np.array([1.0, 0.0, 0.0])
    t2.shape_term = recorder
    _, tr = t2.compute_reward(np.zeros(26), np.zeros(26), False)
    check("M20 集成: compute_reward 传 side_mask 且 terms=coeff*raw",
          got.get("mask") is not None and got["mask"].tolist() == [True, False, True, False, True]
          and abs(tr["shape"] - 2.0 * 1.25) < 1e-12,
          "mask %s shape %.3f" % (got.get("mask"), tr["shape"]))
    from src.train.train_ppo import resolve_stage
    st = cb["stages"]
    check("M20 resume 30M/36M -> stage3(m100, 50g)",
          resolve_stage(st, 30015488.0 / 36000000.0) == 3
          and [s["mass_scale"] for s in st] == [0.25, 0.5, 1.0])




# ---------------- M21：域随机化（robust1）方块位置/朝向/尺寸/质量
def m21():
    BASE_REWARD = {1: -0.35153401616009305, 2: -0.26122920225433033, 3: -0.10901264068444423}
    env = make_env(); env.reset(); t = env.task
    check("M21 默认 cfg 无随机化：full=base / size_delta=0 / mass_full=None",
          t.cube_x_range_full == t.cube_x_range and t.cube_y_range_full == t.cube_y_range
          and t.cube_yaw_full == t.cube_yaw_noise and t.cube_mass_full is None
          and t.cube_size_delta == 0.0 and t.cube_half == 0.03 and t.cube_half0 == 0.03
          and t.cube_z0 == 0.03)
    ok = []
    for _st in (1, 2, 3):
        t._stage_idx = _st - 1
        _r, _terms = t.compute_reward(np.zeros(26), np.zeros(26), False)
        ok.append(abs(_r - BASE_REWARD[_st]) < 1e-12 and _terms["shape"] == 0.0)
    t._stage_idx = 0
    check("M21 默认路径三档 reward 与 M20 锁定值逐位相同", all(ok))
    m0, d0 = env.model, env.data
    check("M21 默认 reset 后 size/mass/inertia/z 不动",
          abs(float(d0.qpos[t.cube_qadr + 2]) - 0.03) < 1e-12
          and abs(float(m0.geom_size[int(t.cube_geoms[0]), 0]) - 0.03) < 1e-12
          and abs(float(m0.body_mass[t.cube_body]) - 0.05) < 1e-12
          and abs(float(m0.body_inertia[t.cube_body, 0]) - 3e-5) < 1e-12)

    FULL = {
        "task": {"cube": {"size_delta": 0.0035,
                          "x_range_full": [0.47, 0.63], "y_range_full": [-0.09, 0.09],
                          "yaw_noise_full": 0.785398, "mass_scale_full": [0.5, 2.0]}},
        "stages": [
            {"name": "r0", "frac": 0.0, "mass_scale": 1.0, "rand_scale": 0.0},
            {"name": "r1", "frac": 0.55, "mass_scale": 1.0, "rand_scale": 0.5},
            {"name": "r2", "frac": 0.85, "mass_scale": 1.0, "rand_scale": 1.0},
        ],
    }
    # rand_scale=0 时必须与 base 逐位相同（不消耗额外随机数）
    ea = make_env(); ea.reset()
    eb = make_env(FULL); eb.reset()
    if eb.task._rand_scale != 0.0:
        eb.task.set_stage(1)
    eb.reset()
    ea.reset()
    check("M21 rand_scale=0 与 base 同 seed 逐位相同（不额外抽随机数）",
          np.array_equal(ea.data.qpos, eb.data.qpos) and np.array_equal(ea.data.qvel, eb.data.qvel),
          "half %.4f/%.4f" % (ea.task.cube_half, eb.task.cube_half))
    check("M21 rand_scale 档位解析 0/0.5/1",
          (eb.task.set_stage(1) or True) and eb.task._rand_scale == 0.0
          and (eb.task.set_stage(2) or True) and eb.task._rand_scale == 0.5
          and (eb.task.set_stage(3) or True) and eb.task._rand_scale == 1.0)
    # 插值：stage2 幅度是 stage3 的一半
    check("M21 插值端点 stage2=(base+full)/2",
          abs(eb.task._rand_lerp(0.50, 0.47, 0.5) - 0.485) < 1e-12
          and abs(eb.task._rand_lerp(0.60, 0.63, 0.5) - 0.615) < 1e-12
          and abs(eb.task._rand_lerp(0.0, 0.785398, 0.5) - 0.392699) < 1e-9)

    def sample(env, n):
        t = env.task
        rows = []
        for _ in range(n):
            env.reset()
            mass = float(env.model.body_mass[t.cube_body])
            half = float(t.cube_half)
            inertia = float(env.model.body_inertia[t.cube_body, 0])
            z = float(env.data.qpos[t.cube_qadr + 2])
            qw = float(env.data.qpos[t.cube_qadr + 3])
            qz = float(env.data.qpos[t.cube_qadr + 6])
            rows.append((half, mass, inertia, z, float(env.data.qpos[t.cube_qadr]),
                         float(env.data.qpos[t.cube_qadr + 1]), 2.0 * np.arctan2(qz, qw)))
        return np.array(rows)

    eb.task.set_stage(3)
    a = sample(eb, 40)
    half, mass, inertia, z, xx, yy, yaw = [a[:, k] for k in range(7)]
    check("M21 stage3 半边长 0.03±0.0035",
          np.all(half >= 0.03 - 0.0035 - 1e-9) and np.all(half <= 0.03 + 0.0035 + 1e-9)
          and half.max() - half.min() > 0.003, "%.4f~%.4f" % (half.min(), half.max()))
    check("M21 stage3 质量 25~100 g",
          np.all(mass >= 0.025 - 1e-9) and np.all(mass <= 0.10 + 1e-9) and mass.max() - mass.min() > 0.02,
          "%.4f~%.4f" % (mass.min(), mass.max()))
    check("M21 stage3 位置/朝向 full 范围",
          np.all(xx >= 0.47 - 1e-9) and np.all(xx <= 0.63 + 1e-9)
          and np.all(yy >= -0.09 - 1e-9) and np.all(yy <= 0.09 + 1e-9)
          and np.all(np.abs(yaw) <= 0.785398 + 1e-6) and np.abs(yaw).max() > 0.3)
    check("M21 stage3 geom_size/惯量/z 与半边长一致",
          np.allclose(z, half, atol=1e-12) and np.allclose(inertia, (2.0 / 3.0) * mass * half * half, atol=1e-12),
          "z-half max %.2e" % float(np.max(np.abs(z - half))))
    # 出生点方块最低角 = 0（yaw 不影响 z 行）
    eb.reset()
    check("M21 随机尺寸出生时 cube_min_corner_z = 0",
          abs(float(eb.task.cube_min_corner_z())) < 1e-9,
          "%.3e" % float(eb.task.cube_min_corner_z()))
    # respawn（推走重刷）不重采样尺寸/质量，只换位置
    tb = eb.task
    h_before, m_before = float(tb.cube_half), float(eb.model.body_mass[tb.cube_body])
    tb._reset_cube_in_place()
    z_after = float(eb.data.qpos[tb.cube_qadr + 2])
    check("M21 回合内重刷保留尺寸/质量、z 贴地",
          abs(float(tb.cube_half) - h_before) < 1e-15
          and abs(float(eb.model.body_mass[tb.cube_body]) - m_before) < 1e-15
          and abs(z_after - h_before) < 1e-12,
          "half %.4f z %.4f" % (h_before, z_after))
    # stage2 半幅
    tb.set_stage(2)
    b = sample(eb, 40)
    check("M21 stage2 半幅：half 0.03±0.00175 / mass 37.5~75 g / yaw<=0.3927",
          np.all(b[:, 0] >= 0.03 - 0.00175 - 1e-9) and np.all(b[:, 0] <= 0.03 + 0.00175 + 1e-9)
          and np.all(b[:, 1] >= 0.0375 - 1e-9) and np.all(b[:, 1] <= 0.075 + 1e-9)
          and np.all(np.abs(b[:, 6]) <= 0.392699 + 1e-6))
    # 回退到 r0：尺寸/质量复位（上一回合是随机尺寸，reset 必须恢复）
    tb.set_stage(1)
    eb.reset()
    check("M21 stage1 回退：half/mass/inertia 恢复名义值",
          abs(float(tb.cube_half) - 0.03) < 1e-12
          and abs(float(eb.model.body_mass[tb.cube_body]) - 0.05) < 1e-12
          and abs(float(eb.model.body_inertia[tb.cube_body, 0]) - 3e-5) < 1e-12)
    # 越界档位安全：rand_scale 回默认 1.0，不崩
    tb.set_stage(4)
    check("M21 越界档位 stage=4 安全（rand_scale=1.0, idx 钳到末档）",
          tb._rand_scale == 1.0 and tb._stage_idx == len(tb.stage_defs) - 1)

    # 质量档与随机质量叠乘（历史 mass_scale 0.5 -> 质量/惯量都按新口径算）
    ecm = make_env({"task": {"cube": {"mass_scale_full": [1.0, 1.0]}},
                    "stages": [{"name": "m050", "frac": 0.0, "mass_scale": 0.5, "rand_scale": 1.0},
                                {"name": "m050b", "frac": 0.5, "mass_scale": 0.5, "rand_scale": 1.0},
                                {"name": "m050c", "frac": 1.0, "mass_scale": 0.5, "rand_scale": 1.0}]})
    ecm.task.set_stage(1)
    ecm.reset()
    h = float(ecm.task.cube_half); mm = float(ecm.model.body_mass[ecm.task.cube_body])
    check("M21 阶段质量 0.5 叠乘：mass=25 g、惯量按 2/3·m·h²",
          abs(mm - 0.025) < 1e-12
          and abs(float(ecm.model.body_inertia[ecm.task.cube_body, 0]) - (2.0 / 3.0) * mm * h * h) < 1e-15)
    # 只开尺寸、不开质量：质量恒 50 g 但尺寸变
    eds = make_env({"task": {"cube": {"size_delta": 0.0035}},
                    "stages": [{"name": "s", "frac": 0.0, "mass_scale": 1.0, "rand_scale": 1.0},
                                {"name": "s2", "frac": 0.5, "mass_scale": 1.0, "rand_scale": 1.0},
                                {"name": "s3", "frac": 1.0, "mass_scale": 1.0, "rand_scale": 1.0}]})
    ads = sample(eds, 20)
    check("M21 只开 size_delta：尺寸变、质量恒 50 g",
          ads[:, 0].max() - ads[:, 0].min() > 0.003 and abs(float(ads[:, 1].max()) - 0.05) < 1e-12
          and abs(float(ads[:, 1].min()) - 0.05) < 1e-12)

    cb = load_configs(["configs/cube_grasp.yaml", "configs/grip_b.yaml", "configs/shape2.yaml",
                       "configs/robust1.yaml"])
    # setConst 派生量（B11）：改尺寸/质量后 invweight0/rbound/subtreemass 必须按新值更新，
    # 否则接触求解仍用旧质量（历史 set_cube_mass_scale 只改 body_mass、惯量不更新的问题也在本批修好）。
    eb.task.set_stage(3)
    eb.reset()
    _m, _mass = eb.model, float(eb.model.body_mass[eb.task.cube_body])
    _h = float(eb.task.cube_half)
    _I = float(eb.model.body_inertia[eb.task.cube_body, 0])
    check("M21 setConst 派生量：invweight0=[1/m, 1/I] / rbound=h*sqrt3 / subtreemass=m",
          abs(float(_m.body_invweight0[eb.task.cube_body, 0]) - 1.0 / _mass) < 1e-6 * (1.0 / _mass)
          and abs(float(_m.body_invweight0[eb.task.cube_body, 1]) - 1.0 / _I) < 1e-6 * (1.0 / _I)
          and abs(float(_m.geom_rbound[int(eb.task.cube_geoms[0])]) - _h * np.sqrt(3.0)) < 1e-9
          and abs(float(_m.body_subtreemass[eb.task.cube_body]) - _mass) < 1e-12,
          "m %.5f I %.2e" % (_mass, _I))
    check("M21 随机尺寸出生后 qpos.z == half 且贴地（派生量与位姿一致）",
          abs(float(eb.data.qpos[eb.task.cube_qadr + 2]) - _h) < 1e-12
          and abs(float(eb.task.cube_min_corner_z())) < 1e-9)
    # B7（review-robust1-e）：robust1 把 8 个跨档奖励数组钉成 parent 末期（stage3）值，
    # 使所有 DR 档的奖励函数与 shape2 36M 末逐项相同（DR 与奖励塑形解耦）。
    _parent = load_configs(["configs/cube_grasp.yaml", "configs/grip_b.yaml", "configs/shape2.yaml"])
    _pin = ["r_goal_coeff", "r_goal_height", "r_goal_dead", "r_reach_coeff",
            "r_contact_coeff", "r_contact_slope", "r_maxHight_coeff", "r_special_height"]
    _rw = cb["task"]["reward"]
    _prw = _parent["task"]["reward"]
    _pin_ok = all(abs(float(_rw[k][i]) - float(_prw[k][2])) < 1e-12
                  for k in _pin for i in range(3))
    check("M21 robust1 奖励数组钉成 parent stage3（8 个跨档数组 × 3 档）", _pin_ok)
    _ck = ["r_goal_height_up", "r_goal_height_mid", "r_goal_height_slope", "r_goal_height_gate_k",
           "r_goal_height_zlow", "r_goal_height_soft", "r_goal_height_clip", "r_goal_height",
           "r_goal_height_dead", "r_lift_gate", "r_contact_slope", "r_goal_dead", "r_goal_coeff",
           "r_reach_coeff", "r_contact_coeff", "r_grip_coeff", "r_shape_coeff", "r_lift_coeff",
           "r_airborne_coeff", "r_move_coeff", "r_cube_coeff", "r_hand_coeff", "r_cube_ofr_distance",
           "r_cube_ofr_coeff", "r_special_height", "r_maxHight_coeff"]
    _nst = len(cb["stages"])
    check("M21 robust1 全部 _c 数组长度 == stages 数（避免 _c 静默钳位）",
          all(len(_rw.get(k, [])) == _nst for k in _ck),
          "nst=%d bad=%s" % (_nst, [k for k in _ck if len(_rw.get(k, [])) != _nst][:3]))
    _stage_eq = all(abs(float(_rw[k][i]) - float(_rw[k][2])) < 1e-12
                    for k in _ck for i in range(3))
    check("M21 robust1 三档奖励系数逐项相同（训练窗 r_* 可跨档比较）", _stage_eq)
    # 配置单源 + 课程推进（36M resume 到 50M：frac 0.72 -> 第 2 档；43M -> 第 3 档）
    from src.train.train_ppo import resolve_stage
    check("M21 robust1 配置单源（full 键 / 50M / rand_scale 0,0.5,1）",
          cb["task"]["cube"]["x_range_full"] == [0.47, 0.63]
          and cb["task"]["cube"]["mass_scale_full"] == [0.5, 2.0]
          and int(cb["train"]["total_steps"]) == 50000000
          and [s["rand_scale"] for s in cb["stages"]] == [0.0, 0.5, 1.0])
    check("M21 robust1 课程推进 20M->1 / 36M->2 / 43M->3（第 i 档 frac 上界语义）",
          resolve_stage(cb["stages"], 20000000.0 / 50000000.0) == 1
          and resolve_stage(cb["stages"], 36015488.0 / 50000000.0) == 2
          and resolve_stage(cb["stages"], 43000000.0 / 50000000.0) == 3)


for fn in (m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m10b, m10c, m11, m12, m13, m14, m15, m16, m17, m18, m19, m20, m21):
    print("\n--- %s ---" % fn.__name__.upper())
    try:
        fn()
    except Exception as e:
        ok = False
        print("[FAIL] %s 异常: %s" % (fn.__name__, e))
print("\nGATE_EXTRA %s" % ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)