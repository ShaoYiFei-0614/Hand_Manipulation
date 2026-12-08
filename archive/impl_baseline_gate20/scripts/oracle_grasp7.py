"""oracle_grasp7：修正腕高之后的抓取扫描。

前面几版把"相对高度"写成了绝对高度（`c[2] + dz` 用 dz=-0.03..0 直接把腕 site 压到地面 0.00~0.02），
手指被地板顶死，当然既夹不住也提不动。home 的腕 site 在 0.1467，指尖到腕的竖直距离 ~0.09，
所以腕应该落在 0.12~0.14（= cube_z + 0.09~0.11），指尖才在方块侧面。
"""
import argparse, itertools, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg
from scripts.oracle_grasp5 import ik_safe


def run(o, hover, dz, track, flex, lift_cm=8, settle=40, close_n=80, per=15):
    c = o.cube0.copy(); q = o.arm_q()
    q, e1 = ik_safe(o, [c[0], c[1], c[2] + hover], q)
    o.d.ctrl[o.arm] = q; o.d.ctrl[o.hand] = o.hand_home.copy()
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    q, e2 = ik_safe(o, [c[0], c[1], c[2] + dz], q)
    o.d.ctrl[o.arm] = q
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    z_after_desc = float(o.t.cube_pos()[2])
    tips_desc = int(o.t.contact_tip.sum())
    h = o.hand_home.copy(); h[0::4] += flex; h[2::4] += flex; h[3::4] += flex*0.7
    o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
    p = o.d.site_xpos[o.wrist].copy()
    steps = max(1, close_n // 10)
    for k in range(1, steps + 1):
        q, _ = ik_safe(o, [p[0] + track * k / steps, p[1], p[2]], q)
        o.d.ctrl[o.arm] = q
        mujoco.mj_step(o.m, o.d, nstep=10*o.env.frame_skip)
    o.t._refresh_contacts()
    tips_close = int(o.t.contact_tip.sum()); z_close = float(o.t.cube_pos()[2])
    p_lift = o.d.site_xpos[o.wrist].copy()
    trace = []
    for k in range(1, lift_cm + 1):
        q, _ = ik_safe(o, [p_lift[0], p_lift[1], p_lift[2] + 0.01*k], q)
        o.d.ctrl[o.arm] = q
        mujoco.mj_step(o.m, o.d, nstep=per*o.env.frame_skip)
        o.t._refresh_contacts()
        trace.append(round(float(o.t.cube_pos()[2]) - c[2], 4))
    return dict(lift=round(float(o.t.cube_pos()[2]) - c[2], 4), max_lift=max(trace),
                z_desc=round(z_after_desc - c[2], 4), z_close=round(z_close - c[2], 4),
                tips_desc=tips_desc, tips_close=tips_close, trace=trace,
                ik=[round(e1, 4), round(e2, 4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--out", default="runs/oracle_grasp7.json")
    args = ap.parse_args()
    o = Oracle(load_cfg(args.config))
    rows = []
    for hover, dz, tr, flex in itertools.product([0.12], [0.09, 0.10, 0.11], [0.0, 0.015], [0.3, 0.5]):
        o.reset(0)
        r = run(o, hover, dz, tr, flex)
        r.update(hover=hover, dz=dz, track=tr, flex=flex)
        rows.append(r)
        print(r, flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    ok = sorted([r for r in rows if r["lift"] > 0.01], key=lambda x: -x["lift"])
    print("抬起 %d/%d" % (len(ok), len(rows)))
    for r in ok[:6]:
        print("OK", r)
    print("最好：", max(rows, key=lambda r: r["max_lift"]))


if __name__ == "__main__":
    main()
