"""oracle_grasp8：抬升过程中持续"补夹"（每毫米再加一点弯曲）+ 放慢抬升速度。

grasp7 在正确腕高下已经能把方块提起来：trace 到 1.02cm，但随后滑脱。原因不是夹不住，
而是抬升时手指与方块的相对角变化把方块挤出去了。这里在抬升过程中持续加深闭合，抵消这个角变化。
"""
import itertools, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg
from scripts.oracle_grasp5 import ik_safe


def run(o, dz, flex0, per_mm, close_per_cm, lift_cm=6, settle=40, close_n=80):
    c = o.cube0.copy(); q = o.arm_q()
    q, e1 = ik_safe(o, [c[0], c[1], c[2] + 0.12], q)
    o.d.ctrl[o.arm] = q; o.d.ctrl[o.hand] = o.hand_home.copy()
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    q, e2 = ik_safe(o, [c[0], c[1], c[2] + dz], q)
    o.d.ctrl[o.arm] = q
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    flex = flex0
    h = o.hand_home.copy(); h[0::4] += flex; h[2::4] += flex; h[3::4] += flex*0.7
    o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
    mujoco.mj_step(o.m, o.d, nstep=close_n*o.env.frame_skip)
    o.t._refresh_contacts()
    tips_close = int(o.t.contact_tip.sum())
    p = o.d.site_xpos[o.wrist].copy()
    trace = []
    for k in range(1, lift_cm*10 + 1):
        q, _ = ik_safe(o, [p[0], p[1], p[2] + 0.001*k], q)
        o.d.ctrl[o.arm] = q
        if k % 10 == 0:
            flex += close_per_cm
            h = o.hand_home.copy(); h[0::4] += flex; h[2::4] += flex; h[3::4] += flex*0.7
            o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
        mujoco.mj_step(o.m, o.d, nstep=per_mm*o.env.frame_skip)
        trace.append(round(float(o.t.cube_pos()[2]) - c[2], 4))
    return dict(lift=trace[-1], max_lift=max(trace), tips_close=tips_close,
                trace_mm=[trace[i] for i in range(9, len(trace), 10)])


o = Oracle(load_cfg(["configs/cube_grasp.yaml"]))
rows = []
for dz, flex0, per_mm, cpc in itertools.product([0.09, 0.10], [0.3, 0.45], [3, 8], [0.0, 0.05, 0.1]):
    o.reset(0)
    r = run(o, dz, flex0, per_mm, cpc)
    r.update(dz=dz, flex0=flex0, per_mm=per_mm, close_per_cm=cpc)
    rows.append(r); print(r, flush=True)
json.dump(rows, open("runs/oracle_grasp8.json", "w"), indent=1)
best = max(rows, key=lambda r: r["max_lift"])
print("最好 max_lift %.4f" % best["max_lift"], best)
print("能抬 >2cm 的组数：", sum(1 for r in rows if r["max_lift"] > 0.02), "/", len(rows))
