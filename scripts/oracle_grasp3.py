"""oracle：保持 home 腕高，只闭合手指再抬腕——检验"home 高度上能否夹住方块"。

home 时 5 指尖已经在 z≈0.05、方块在 0.03，横向张开 0.116m。若闭合能把指尖收进 0.03，
就说明"抓"在几何上成立，剩下的纯粹是策略探索问题。
"""
import argparse, itertools, json
import numpy as np, mujoco, yaml
from scripts.oracle_grasp2 import Oracle, load_cfg


def run(o, add_flex, add_pip, add_thumb, dz=0.09, settle=80, hold=90):
    c = o.cube0.copy()
    q0 = o.arm_q()                      # 不动臂：保持 home
    h = o.hand_home.copy()
    h[0::4] += add_flex                 # J0 四指 mcp_flex（含拇指 J0）
    h[2::4] += add_pip                  # J2 pip
    h[3::4] += add_pip * 0.7            # J3 dip
    h[1] += add_thumb                   # 拇指对掌
    h[2] += add_thumb * 0.6             # 拇指 J2
    o.drive(q0, h, settle)
    tips = int(o.t.contact_tip.sum())
    z_close = float(o.t.cube_pos()[2])
    q, e = o.ik([c[0], c[1], c[2] + dz + 0.108], q0)   # 抬腕（home 腕高 ≈ 方块中心 +0.108）
    o.drive(q, h, hold)
    z_end = float(o.t.cube_pos()[2])
    return dict(lift=round(z_end - c[2], 4), z_close=round(z_close - c[2], 4), tips=tips,
                ik=round(e, 4), disp=round(float(np.linalg.norm(o.t.cube_pos()[:2] - c[:2])), 3),
                ncon=int(o.d.ncon))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="runs/oracle_grasp3.json")
    args = ap.parse_args()
    o = Oracle(load_cfg(args.config))
    rows = []
    for af, apip, ath in itertools.product([0.0, 0.3, 0.6], [0.0, 0.3, 0.6], [0.0, 0.4]):
        for seed in range(args.seeds):
            o.reset(seed)
            r = run(o, af, apip, ath)
            r.update(add_flex=af, add_pip=apip, add_thumb=ath, seed=seed)
            rows.append(r)
            print(r, flush=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    ok = [r for r in rows if r["lift"] > 0.01]
    print("== 抬起来 %d/%d ==" % (len(ok), len(rows)))
    for r in sorted(rows, key=lambda x: -x["lift"])[:5]:
        print("best", r)


if __name__ == "__main__":
    main()
