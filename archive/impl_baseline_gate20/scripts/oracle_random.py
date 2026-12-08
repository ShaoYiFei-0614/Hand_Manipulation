"""随机搜索：存不存在任何一种手部姿态，在"腕抬高 9cm"时能把方块带起来。

做法：reset 后把腕 IK 到"方块中心 + 8cm"、随机采样 20 个手关节目标、闭合 60 帧，
再抬腕 9cm，记录方块是否跟随。若全部 fail，说明几何/摩擦上就抓不住。
"""
import argparse, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg


def trial(o, rng, hover=0.08, dz=0.09, settle=60, hold=90):
    c = o.cube0.copy()
    q0 = o.arm_q()
    q, e = o.ik([c[0], c[1], c[2] + hover], q0)
    lo = o.hand_lows; hi = np.minimum(o.hand_highs, o.m.actuator_ctrlrange[o.hand, 1])
    h = o.hand_home + rng.uniform(-0.6, 1.2, len(o.hand))
    h[0::4] = np.clip(h[0::4], 0.0, 1.6)     # flex 只往"弯"的方向采样
    h[2::4] = np.clip(h[2::4], 0.0, 1.7)
    o.drive(q, h, settle)
    tips = int(o.t.contact_tip.sum())
    z_close = float(o.t.cube_pos()[2])
    q2, e2 = o.ik([c[0], c[1], c[2] + hover + dz], q)
    o.drive(q2, h, hold)
    z_end = float(o.t.cube_pos()[2])
    return dict(lift=round(z_end - c[2], 4), z_close=round(z_close - c[2], 4), tips=tips,
                ncon=int(o.d.ncon), h=np.round(h, 3).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="runs/oracle_random.json")
    args = ap.parse_args()
    o = Oracle(load_cfg(args.config))
    rng = np.random.RandomState(0)
    rows = []
    for i in range(args.n):
        o.reset(i % 4)
        r = trial(o, rng)
        r["i"] = i
        rows.append(r)
        if r["lift"] > 0.005 or i % 20 == 0:
            print(i, {k: v for k, v in r.items() if k != "h"}, flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    lf = sorted(rows, key=lambda x: -x["lift"])[:3]
    print("== 最大抬起 ==", [x["lift"] for x in lf], "能抬(>1cm)：", sum(1 for x in rows if x["lift"] > 0.01))
    print("最好那组 h =", lf[0]["h"])


if __name__ == "__main__":
    main()
