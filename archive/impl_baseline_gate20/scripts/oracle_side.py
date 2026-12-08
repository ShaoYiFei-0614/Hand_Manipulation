"""侧向抓取 oracle：把腕翻转 90°（掌心朝水平），手指从上方垂到方块两侧再闭合。

顶部抓取在这套几何下闭合是"竖直"的（指尖向上扫过方块顶部），抓不住；
侧向抓取闭合是"水平"的（指尖朝掌心收），才是正常夹持。
"""
import argparse, itertools, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg


def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def ik_pose(o, p_target, q_target, q_init, iters=400, step=0.5, w_rot=0.35):
    q = q_init.copy()
    lo = o.m.actuator_ctrlrange[o.arm, 0]; hi = o.m.actuator_ctrlrange[o.arm, 1]
    for _ in range(iters):
        o.set_arm_q(q)
        bid = o.m.site_bodyid[o.wrist]
        jp = np.zeros((3, o.m.nv)); jr = np.zeros((3, o.m.nv))
        mujoco.mj_jacSite(o.m, o.d, jp, jr, o.wrist)
        ep = np.asarray(p_target) - o.d.site_xpos[o.wrist]
        cq = o.d.xquat[bid]
        # 四元数误差 -> 轴角
        dq = quat_mul(q_target, np.array([cq[0], -cq[1], -cq[2], -cq[3]]))
        if dq[0] < 0: dq = -dq
        ang = 2*np.arccos(np.clip(dq[0], -1, 1)); ax = dq[1:]/max(1e-9, np.linalg.norm(dq[1:]))
        er = ax * ang
        if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < 1e-2:
            break
        J = np.vstack([jp[:, o.arm_dofs], w_rot * jr[:, o.arm_dofs]])
        e = np.concatenate([step*ep, w_rot*step*er])
        q = np.clip(q + np.linalg.pinv(J) @ e, lo, hi)
    o.set_arm_q(q)
    return q, float(np.linalg.norm(o.d.site_xpos[o.wrist]-np.asarray(p_target)))


def trial(o, roll_deg, hover, flex, thumb, lift_dz=0.08, settle=70, hold=90):
    c = o.cube0.copy(); q0 = o.arm_q()
    p0 = o.d.site_xpos[o.wrist].copy(); b0 = o.m.site_bodyid[o.wrist]
    q_w = o.d.xquat[b0].copy()
    th = np.deg2rad(roll_deg)/2
    q_target = quat_mul(q_w, np.array([np.cos(th), np.sin(th), 0, 0]))  # 绕腕局部 x 轴翻转
    q1, e1 = ik_pose(o, [p0[0], p0[1], c[2] + hover], q_target, q0)
    o.d.ctrl[o.arm] = q1; o.d.ctrl[o.hand] = np.clip(o.hand_home, o.hand_lows, o.hand_highs)
    mujoco.mj_step(o.m, o.d, nstep=40*o.env.frame_skip)
    h = o.hand_home.copy(); h[0::4] += flex; h[2::4] += flex; h[3::4] += flex*0.7
    h[1] += thumb; h[2] += thumb*0.6
    o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    o.t._refresh_contacts(); tips = int(o.t.contact_tip.sum()); z_close = float(o.t.cube_pos()[2])
    q2, e2 = ik_pose(o, [p0[0], p0[1], c[2] + hover + lift_dz], q_target, q1)
    o.d.ctrl[o.arm] = q2
    mujoco.mj_step(o.m, o.d, nstep=hold*o.env.frame_skip)
    o.t._refresh_contacts()
    z_end = float(o.t.cube_pos()[2])
    return dict(lift=round(z_end-c[2], 4), z_close=round(z_close-c[2], 4), tips=tips,
                err=[round(e1, 4), round(e2, 4)], ncon=int(o.d.ncon))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="runs/oracle_side.json")
    args = ap.parse_args()
    o = Oracle(load_cfg(args.config))
    rows = []
    for roll, hover, flex, th in itertools.product([90, -90, 60], [0.10, 0.08, 0.06], [0.4, 0.7], [0.3]):
        for seed in range(args.seeds):
            o.reset(seed)
            try:
                r = trial(o, roll, hover, flex, th)
            except Exception as ex:
                r = dict(err=str(ex), lift=-9)
            r.update(roll=roll, hover=hover, flex=flex, seed=seed)
            rows.append(r); print(r, flush=True)
    json.dump(rows, open(args.out, "w"), indent=1, default=float)
    ok = sorted([r for r in rows if r.get("lift", -9) > 0.01], key=lambda x: -x["lift"])
    print("侧向抓取成功 %d/%d" % (len(ok), len(rows)))
    for r in ok[:6]: print("OK", r)


if __name__ == "__main__":
    main()
