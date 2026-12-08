"""细扫描：腕高在 home 附近 ±3.5cm × 弯曲 0.2~0.5，找能真正夹住方块再抬起来的组合。

前面几轮扫描的腕高跨度太大（home 0.1467 直接跳到 0.11），恰好跳过了"指尖落在方块侧面"的窗口。
"""
import argparse, itertools, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg


def trial(o, dz_wrist, flex, thumb, settle=70, hold=90, lift_dz=0.09):
    c = o.cube0.copy()
    q0 = o.arm_q()
    p0 = o.d.site_xpos[o.wrist].copy()
    q, e = o.ik([p0[0], p0[1], p0[2] + dz_wrist], q0)   # 腕相对 home 升降
    h = o.hand_home.copy()
    h[0::4] += flex; h[2::4] += flex; h[3::4] += flex * 0.7
    h[1] += thumb; h[2] += thumb * 0.6
    o.drive(q, h, settle)
    tips = int(o.t.contact_tip.sum())
    z_close = float(o.t.cube_pos()[2])
    q2, e2 = o.ik([p0[0], p0[1], p0[2] + dz_wrist + lift_dz], q)
    o.drive(q2, h, hold)
    z_end = float(o.t.cube_pos()[2])
    return dict(lift=round(z_end - c[2], 4), z_close=round(z_close - c[2], 4), tips=tips,
                ik=[round(e, 4), round(e2, 4)],
                disp=round(float(np.linalg.norm(o.t.cube_pos()[:2] - c[:2])), 3), ncon=int(o.d.ncon))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="runs/oracle_grasp4.json")
    args = ap.parse_args()
    o = Oracle(load_cfg(args.config))
    rows = []
    for dz, flex, th in itertools.product([-0.035, -0.025, -0.015, -0.005, 0.0], [0.2, 0.3, 0.4, 0.5], [0.0, 0.3]):
        for seed in range(args.seeds):
            o.reset(seed)
            r = trial(o, dz, flex, th)
            r.update(dz=dz, flex=flex, thumb=th, seed=seed)
            rows.append(r)
    json.dump(rows, open(args.out, "w"), indent=1)
    ok = sorted([r for r in rows if r["lift"] > 0.01], key=lambda x: -x["lift"])
    print("抬起来 %d/%d" % (len(ok), len(rows)))
    for r in ok[:8]:
        print("OK", r)
    best = sorted(rows, key=lambda x: -x["lift"])[:5]
    for r in best:
        print("top", r)
    print("接触最好的几组：")
    for r in sorted(rows, key=lambda x: (-x["tips"], -x["lift"]))[:6]:
        print("  tips", r["tips"], "lift", r["lift"], "dz", r["dz"], "flex", r["flex"], "thumb", r["thumb"])


if __name__ == "__main__":
    main()
