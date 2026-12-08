"""oracle_grasp9：把已经能抬起 3.4cm 的那组调成"抬到 8cm 并保持"。"""
import itertools, json
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg
from scripts.oracle_grasp5 import ik_safe


def run(o, dz, flex0, per_mm, cpc, lift_cm=8, hold_frames=50, settle=40, close_n=80):
    c = o.cube0.copy(); q = o.arm_q()
    q, _ = ik_safe(o, [c[0], c[1], c[2] + 0.12], q)
    o.d.ctrl[o.arm] = q; o.d.ctrl[o.hand] = o.hand_home.copy()
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    q, _ = ik_safe(o, [c[0], c[1], c[2] + dz], q)
    o.d.ctrl[o.arm] = q
    mujoco.mj_step(o.m, o.d, nstep=settle*o.env.frame_skip)
    flex = flex0
    def set_hand(f):
        h = o.hand_home.copy(); h[0::4] += f; h[2::4] += f; h[3::4] += f*0.7
        o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
    set_hand(flex)
    mujoco.mj_step(o.m, o.d, nstep=close_n*o.env.frame_skip)
    o.t._refresh_contacts(); tips = int(o.t.contact_tip.sum())
    p = o.d.site_xpos[o.wrist].copy()
    trace = []
    for k in range(1, lift_cm*10 + 1):
        q, _ = ik_safe(o, [p[0], p[1], p[2] + 0.001*k], q)
        o.d.ctrl[o.arm] = q
        if k % 10 == 0:
            flex += cpc; set_hand(flex)
        mujoco.mj_step(o.m, o.d, nstep=per_mm*o.env.frame_skip)
        trace.append(round(float(o.t.cube_pos()[2]) - c[2], 4))
    # 末端保持
    mujoco.mj_step(o.m, o.d, nstep=hold_frames*o.env.frame_skip)
    return dict(final=round(float(o.t.cube_pos()[2]) - c[2], 4), max_lift=max(trace),
                at_mm=[trace[i] for i in range(9, len(trace), 10)], tips=tips)


o = Oracle(load_cfg(["configs/cube_grasp.yaml"]))
rows = []
for dz, flex0, per_mm, cpc in itertools.product([0.085, 0.09, 0.095], [0.25, 0.3, 0.35], [2, 3], [0.02, 0.04]):
    o.reset(0)
    r = run(o, dz, flex0, per_mm, cpc)
    r.update(dz=dz, flex0=flex0, per_mm=per_mm, cpc=cpc)
    rows.append(r)
    print(r, flush=True)
json.dump(rows, open("runs/oracle_grasp9.json", "w"), indent=1)
best = max(rows, key=lambda r: r["final"])
print("最好 final %.4f" % best["final"], best)
print("抬起 >5cm 的组数：", sum(1 for r in rows if r["max_lift"] > 0.05), "/", len(rows))
