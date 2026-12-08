"""脚本 oracle：检验"张开接近 → 下探 → 闭合 → 抬腕"能否真的把方块带起来。

与 sweep 版区别：接近时手指是张开的（flex 归零），下探到方块侧面后才闭合，
避免"在空中闭合、从上方拍下去"。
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
        self.wrist = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "r_wrist_imu_frame")
        assert self.wrist >= 0, "找不到 r_wrist_imu_frame site"
        self.arm = list(self.t.act_ids[:6])
        self.hand = list(self.t.act_ids[6:])
        self.arm_dofs = [self.m.jnt_dofadr[self.m.actuator_trnid[a, 0]] for a in self.arm]
        self.arm_qadr = [self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]] for a in self.arm]
        self.hand_lows = self.m.actuator_ctrlrange[self.hand, 0]
        self.hand_highs = self.m.actuator_ctrlrange[self.hand, 1]

    def reset(self, seed):
        self.env.task.rng = np.random.RandomState(seed)
        self.env.reset()
        self.cube0 = self.t.cube_pos().copy()
        self.hand_home = np.array([self.d.ctrl[a] for a in self.hand])
        return self.cube0

    def arm_q(self):
        return np.array([self.d.qpos[a] for a in self.arm_qadr])

    def set_arm_q(self, q):
        for a, v in zip(self.arm_qadr, q):
            self.d.qpos[a] = v
        mujoco.mj_forward(self.m, self.d)

    def ik(self, p_target, q_init, iters=300, step=0.5):
        q = q_init.copy()
        lo = self.m.actuator_ctrlrange[self.arm, 0]; hi = self.m.actuator_ctrlrange[self.arm, 1]
        for _ in range(iters):
            self.set_arm_q(q)
            jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.wrist)
            err = np.asarray(p_target) - self.d.site_xpos[self.wrist]
            if np.linalg.norm(err) < 1e-3:
                break
            q = np.clip(q + np.linalg.pinv(jp[:, self.arm_dofs]) @ (step * err), lo, hi)
        self.set_arm_q(q)
        return q, float(np.linalg.norm(self.d.site_xpos[self.wrist] - np.asarray(p_target)))

    def drive(self, arm_q, hand_q, nframe):
        self.d.ctrl[self.arm] = arm_q
        self.d.ctrl[self.hand] = np.clip(hand_q, self.hand_lows, self.hand_highs)
        mujoco.mj_step(self.m, self.d, nstep=nframe * self.env.frame_skip)
        self.t._refresh_contacts()

    def pose_hand(self, flex, abd, thumb_abd, pip_scale=1.0, dip_scale=1.0):
        h = self.hand_home.copy()
        h[0::4] = flex + 0 * h[0::4]
        h[1::4] = abd
        h[2::4] = flex * pip_scale
        h[3::4] = flex * dip_scale
        h[0] = flex            # 拇指 J0
        h[1] = thumb_abd       # 拇指 J1（对掌）
        h[2] = flex * 0.8      # 拇指 J2
        h[3] = flex * 0.5      # 拇指 J3
        return h

    def lift(self, depth, flex, abd, thumb_abd, h_high=0.12, dz=0.09):
        c = self.cube0
        q0 = self.arm_q()
        q, e1 = self.ik([c[0], c[1], c[2] + h_high], q0)
        self.drive(q, self.pose_hand(0.0, 0.0, 0.0), 40)          # 张开手悬停
        q, e2 = self.ik([c[0], c[1], c[2] + depth], q)             # 下探
        self.drive(q, self.pose_hand(0.0, 0.0, 0.0), 40)
        z_before = float(self.t.cube_pos()[2])
        q, e3 = self.ik([c[0], c[1], c[2] + depth], q)
        self.drive(q, self.pose_hand(flex, abd, thumb_abd), 60)    # 闭合
        z_close = float(self.t.cube_pos()[2])
        contact = int(self.t.contact_tip.sum())
        q, e4 = self.ik([c[0], c[1], c[2] + depth + dz], q)        # 抬腕
        self.drive(q, self.pose_hand(flex, abd, thumb_abd), 90)
        z_end = float(self.t.cube_pos()[2])
        return dict(lift=round(z_end - c[2], 4), z_close=round(z_close - c[2], 4),
                    ik=[round(x, 4) for x in (e1, e2, e3, e4)], tips=contact,
                    disp=round(float(np.linalg.norm(self.t.cube_pos()[:2] - c[:2])), 3),
                    ncon=int(self.d.ncon))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="runs/oracle_grasp2.json")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    o = Oracle(cfg)
    rows = []
    for depth, flex, abd, th in itertools.product([0.09, 0.07, 0.05], [0.8, 1.2, 1.6], [0.0], [0.5]):
        for seed in range(args.seeds):
            o.reset(seed)
            r = o.lift(depth, flex, abd, th)
            r.update(depth=depth, flex=flex, seed=seed)
            rows.append(r)
            print(r, flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    ok = [r for r in rows if r["lift"] > 0.01]
    print("== 抬起来 %d/%d ==" % (len(ok), len(rows)))
    for r in sorted(rows, key=lambda x: -x["lift"])[:5]:
        print("best", r)


if __name__ == "__main__":
    main()
