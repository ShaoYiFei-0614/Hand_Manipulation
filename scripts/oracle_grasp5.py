"""oracle_grasp5：连续抬升版（修正前几版的关键缺陷）。

前几版抬腕是"把臂 qpos 直接写到目标位（teleport）"，手指随臂瞬移 8-9cm，
抓握在一步之内被硬生生扯开，所以 lift 恒为 0——那是测量方法的错，不是物理的错。
本版抬腕走一路 IK 目标点，每点只给 ctrl、让 PD 带着臂真的抬上去。
"""
import argparse, itertools, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg


def ik_safe(o, p_target, q_init, iters=200, step=0.5):
    """跑 IK 但把仿真状态原样恢复，避免 teleport 污染动力学。"""
    qpos = o.d.qpos.copy(); qvel = o.d.qvel.copy()
    try:
        q, e = o.ik(p_target, q_init, iters=iters, step=step)
    finally:
        o.d.qpos[:] = qpos; o.d.qvel[:] = qvel
        mujoco.mj_forward(o.m, o.d)
    return q, e


def run(o, dz, flex, thumb_abd=0.0, lift_cm=8, settle=40, close_n=60, per=15):
    c = o.cube0.copy()
    p_start = o.d.site_xpos[o.wrist].copy()
    q = o.arm_q()
    h0 = o.hand_home.copy()
    # 1) 悬停到方块正上方
    q, e1 = ik_safe(o, [c[0], c[1], c[2] + dz + 0.10], q)
    o.d.ctrl[o.arm] = q; o.d.ctrl[o.hand] = h0
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    # 2) 下探
    q, e2 = ik_safe(o, [c[0], c[1], c[2] + dz], q)
    o.d.ctrl[o.arm] = q
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    z_before = float(o.t.cube_pos()[2])
    # 3) 闭合
    h = o.hand_home.copy(); h[0::4] += flex; h[2::4] += flex; h[3::4] += flex*0.7
    h[1] += thumb_abd; h[2] += thumb_abd*0.6
    o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
    mujoco.mj_step(o.m, o.d, nstep=close_n*o.env.frame_skip)
    o.t._refresh_contacts()
    tips_close = int(o.t.contact_tip.sum())
    z_close = float(o.t.cube_pos()[2])
    # 4) 连续抬升：每 1cm 一个 IK 目标，PD 带臂真的抬
    p_lift = o.d.site_xpos[o.wrist].copy()
    trace = []
    for k in range(1, lift_cm + 1):
        q, _ = ik_safe(o, [p_lift[0], p_lift[1], p_lift[2] + 0.01*k], q)
        o.d.ctrl[o.arm] = q
        mujoco.mj_step(o.m, o.d, nstep=per*o.env.frame_skip)
        o.t._refresh_contacts()
        trace.append(round(float(o.t.cube_pos()[2]) - c[2], 4))
    z_end = float(o.t.cube_pos()[2])
    return dict(lift=round(z_end - c[2], 4), z_close=round(z_close - c[2], 4),
                tips_close=tips_close, max_lift=max(trace), trace=trace,
                ik=[round(e1, 4), round(e2, 4)], ncon=int(o.d.ncon))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="runs/oracle_grasp5.json")
    args = ap.parse_args()
    o = Oracle(load_cfg(args.config))
    rows = []
    for dz, flex in itertools.product([-0.02, -0.01, 0.0], [0.2, 0.35, 0.5]):
        for seed in range(args.seeds):
            o.reset(seed)
            r = run(o, dz, flex)
            r.update(dz=dz, flex=flex, seed=seed)
            rows.append(r)
            print(r, flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    ok = sorted([r for r in rows if r["lift"] > 0.01], key=lambda x: -x["lift"])
    print("抬起 %d/%d" % (len(ok), len(rows)))
    for r in ok[:5]:
        print("OK", r)


if __name__ == "__main__":
    main()
