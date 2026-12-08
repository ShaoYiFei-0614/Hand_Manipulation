"""脚本 oracle：枚举"腕高 × 手指弯曲"，检验方块在几何上能否被抓起来。

用途：把"策略学不会"与"物理抓不住"分开。每组配置 = 把腕用 IK 摆到方块正上方某高度、
手指按指定弯曲量闭合、再整体抬腕 8cm，看方块是否跟着走。
"""
import argparse, itertools, json
import numpy as np, mujoco, yaml


def deep(d, s):
    for k, v in s.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep(d[k], v)
        else:
            d[k] = v


def load_cfg(paths):
    cfg = {}
    for p in paths:
        deep(cfg, yaml.safe_load(open(p, encoding="utf-8")))
    return cfg


class Oracle:
    def __init__(self, cfg, seed=0):
        from src.envs.mujoco_env import MujocoEnv
        self.env = MujocoEnv(cfg, seed=seed)
        self.m, self.d = self.env.model, self.env.data
        self.t = self.env.task
        # 模型里没有 "r_wrist" site（只有 r_wrist_imu_frame），名字写错会得到 -1，
        # 而 site_xpos[-1] 是"最后一个 site"——静默取到小指远端，IK 就永远不收敛。
        self.wrist = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "r_wrist_imu_frame")
        assert self.wrist >= 0, "找不到 r_wrist_imu_frame site"
        self.arm = list(self.t.act_ids[:6])
        self.hand = list(self.t.act_ids[6:])
        self.arm_dofs = [self.m.jnt_dofadr[self.m.actuator_trnid[a, 0]] for a in self.arm]
        self.arm_qadr = [self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]] for a in self.arm]
        self.home = np.array([cfg["robot"]["home"][self.t.joint_names.index(
            self.m.joint(self.m.actuator_trnid[a, 0]).name)] for a in self.arm]) if False else None

    def reset(self, seed):
        self.env.task.rng = np.random.RandomState(seed)
        self.env.reset()
        return self.t.cube_pos().copy()

    def arm_q(self):
        return np.array([self.d.qpos[a] for a in self.arm_qadr])

    def set_arm_q(self, q):
        for a, v in zip(self.arm_qadr, q):
            self.d.qpos[a] = v
        mujoco.mj_forward(self.m, self.d)

    def ik_wrist(self, p_target, q_init, iters=200, step=0.4):
        q = q_init.copy()
        for _ in range(iters):
            self.set_arm_q(q)
            jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.wrist)
            err = np.asarray(p_target) - self.d.site_xpos[self.wrist]
            if np.linalg.norm(err) < 1e-3:
                break
            dq = np.linalg.pinv(jp[:, self.arm_dofs]) @ (step * err)
            lo = self.m.actuator_ctrlrange[self.arm, 0]; hi = self.m.actuator_ctrlrange[self.arm, 1]
            q = np.clip(q + dq, lo, hi)
        self.set_arm_q(q)
        return q, float(np.linalg.norm(self.d.site_xpos[self.wrist] - np.asarray(p_target)))

    def drive(self, arm_q, hand_q, nframe):
        lo = self.m.actuator_ctrlrange[self.t.act_ids, 0]; hi = self.m.actuator_ctrlrange[self.t.act_ids, 1]
        self.d.ctrl[self.arm] = arm_q
        self.d.ctrl[self.hand] = np.clip(hand_q, lo[6:], hi[6:])
        mujoco.mj_step(self.m, self.d, nstep=nframe * self.env.frame_skip)

    def run(self, dh, curl, thumb, settle=60, lift=90, dz=0.08):
        cube0 = self.t.cube_pos().copy()
        hand_home = np.array([self.d.ctrl[a] for a in self.hand])
        q0 = self.arm_q()
        p0 = self.d.site_xpos[self.wrist].copy()
        # 腕先摆到方块正上方 dh（相对方块中心），保持当前腕姿态
        p_t = np.array([cube0[0], cube0[1], cube0[2] + dh])
        q, err = self.ik_wrist(p_t, q0)
        hand_q = hand_home.copy()
        hand_q[0::4] += curl          # 每个手指的 J0（mcp_flex）
        hand_q[1::4] += thumb * 0.5   # J1（mcp_abd/拇指外展）
        hand_q[2::4] += curl * 1.2    # J2（pip）
        hand_q[3::4] += curl * 0.8    # J3（dip）
        self.drive(q, hand_q, settle)
        z_close = float(self.t.cube_pos()[2])
        p1 = np.array([p_t[0], p_t[1], p_t[2] + dz])
        q2, err2 = self.ik_wrist(p1, q)
        self.drive(q2, hand_q, lift)
        z_end = float(self.t.cube_pos()[2])
        disp = float(np.linalg.norm(self.t.cube_pos()[:2] - cube0[:2]))
        return dict(cube_z0=round(float(cube0[2]), 4), ik_err=round(err, 4),
                    wrist_z=round(float(self.d.site_xpos[self.wrist][2]), 4),
                    z_close=round(z_close, 4), z_end=round(z_end, 4),
                    lift=round(z_end - float(cube0[2]), 4), disp=round(disp, 3),
                    ncon=int(self.d.ncon))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="runs/oracle_grasp.json")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    o = Oracle(cfg)
    rows = []
    for dh, curl, thumb in itertools.product([0.09, 0.11, 0.13], [0.2, 0.5, 0.8], [0.0, 0.6]):
        for seed in range(args.seeds):
            o.reset(seed)
            r = o.run(dh, curl, thumb)
            r.update(dh=dh, curl=curl, thumb=thumb, seed=seed)
            rows.append(r)
            print(r, flush=True)
    import json as _json
    _json.dump(rows, open(args.out, "w"), indent=1)
    ok = [r for r in rows if r["lift"] > 0.01]
    print("== 能抬起来的组合：%d/%d ==" % (len(ok), len(rows)))
    for r in sorted(rows, key=lambda x: -x["lift"])[:5]:
        print("best", r)


if __name__ == "__main__":
    main()
