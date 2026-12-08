"""oracle_grasp6：闭合时让腕跟着指尖的"圆弧"往 +x 退一点，避免把方块推走，再连续抬升。

前几版的错误：
1) 抬腕用 teleport（直接写 qpos），一步就把手指从方块上扯开 → lift 恒 0（测量法错）；
2) 闭合时腕完全不动，而指尖闭合是"圆弧"：y 方向收 1.3cm 的同时 x 方向回扫 ~4cm，
   方块被"推"而不是被"夹"（实测被推走 1.7cm）。
本版闭合期间同步平移腕，把指尖压在方块侧面而不是扫过它。
"""
import argparse, itertools, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg
from scripts.oracle_grasp5 import ik_safe


def run(o, dz, flex, track, lift_cm=8, settle=40, close_n=80, per=15):
    c = o.cube0.copy()
    q = o.arm_q()
    q, e1 = ik_safe(o, [c[0], c[1], c[2] + dz + 0.10], q)
    o.d.ctrl[o.arm] = q; o.d.ctrl[o.hand] = o.hand_home.copy()
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    q, e2 = ik_safe(o, [c[0], c[1], c[2] + dz], q)
    o.d.ctrl[o.arm] = q
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    z_before = float(o.t.cube_pos()[2])
    xy_before = o.t.cube_pos()[:2].copy()
    h = o.hand_home.copy(); h[0::4] += flex; h[2::4] += flex; h[3::4] += flex*0.7
    o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
    # 闭合期间每 10 帧推进一次腕的 x 目标
    p = o.d.site_xpos[o.wrist].copy()
    steps = max(1, close_n // 10)
    for k in range(1, steps + 1):
        q, _ = ik_safe(o, [p[0] + track * k / steps, p[1], p[2]], q)
        o.d.ctrl[o.arm] = q
        mujoco.mj_step(o.m, o.d, nstep=10*o.env.frame_skip)
    o.t._refresh_contacts()
    tips_close = int(o.t.contact_tip.sum())
    z_close = float(o.t.cube_pos()[2])
    drift = float(np.linalg.norm(o.t.cube_pos()[:2] - xy_before))
    p_lift = o.d.site_xpos[o.wrist].copy()
    trace = []
    for k in range(1, lift_cm + 1):
        q, _ = ik_safe(o, [p_lift[0], p_lift[1], p_lift[2] + 0.01*k], q)
        o.d.ctrl[o.arm] = q
        mujoco.mj_step(o.m, o.d, nstep=per*o.env.frame_skip)
        o.t._refresh_contacts()
        trace.append(round(float(o.t.cube_pos()[2]) - c[2], 4))
    return dict(lift=round(float(o.t.cube_pos()[2]) - c[2], 4), z_close=round(z_close - c[2], 4),
                tips=tips_close, drift=round(drift, 3), max_lift=max(trace), trace=trace,
                ik=[round(e1, 4), round(e2, 4)], ncon=int(o.d.ncon))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--out", default="runs/oracle_grasp6.json")
    args = ap.parse_args()
    o = Oracle(load_cfg(args.config))
    rows = []
    for dz, tr, flex in itertools.product([-0.03, -0.02, -0.01], [0.0, 0.01, 0.02, 0.03], [0.4]):
        o.reset(0)
        r = run(o, dz, flex, tr)
        r.update(dz=dz, track=tr, flex=flex)
        rows.append(r)
        print(r, flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    ok = sorted([r for r in rows if r["lift"] > 0.01], key=lambda x: -x["lift"])
    print("抬起 %d/%d" % (len(ok), len(rows)))
    for r in ok[:6]:
        print("OK", r)


if __name__ == "__main__":
    main()
