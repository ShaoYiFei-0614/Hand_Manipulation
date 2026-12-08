# -*- coding: utf-8 -*-
"""录制"脚本 oracle 抓取"的视频：证明手能抓住 6cm 方块并把它抬起来。"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco, imageio
from scripts.oracle_grasp2 import Oracle, load_cfg
from scripts.oracle_grasp5 import ik_safe

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/videos/oracle_grasp.mp4")
ap.add_argument("--dz", type=float, default=0.09)
ap.add_argument("--flex", type=float, default=0.3)
ap.add_argument("--per-mm", type=int, default=2)
ap.add_argument("--cpc", type=float, default=0.02)
ap.add_argument("--lift-cm", type=int, default=8)
ap.add_argument("--hold", type=int, default=50)
a = ap.parse_args()

o = Oracle(load_cfg(["configs/cube_grasp.yaml"]))
o.reset(0)
c = o.cube0.copy()
rend = mujoco.Renderer(o.m, height=480, width=640)
cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 160.0, -14.0, 0.55
cam.lookat[:] = (0.52, 0.0, 0.09)
frames, marks = [], []

def step(n, tag=""):
    for _ in range(n):
        mujoco.mj_step(o.m, o.d)
        if o.d.time > 0 and int(round(o.d.time / (o.m.opt.timestep * 10))) % 2 == 0:
            pass
    return None

def snap(tag):
    rend.update_scene(o.d, camera=cam)
    frames.append(rend.render())
    marks.append((len(frames) - 1, tag, round(float(o.t.cube_pos()[2]), 4)))

def run(n, tag, every=10):
    for i in range(n):
        mujoco.mj_step(o.m, o.d)
        if i % every == 0:
            snap(tag)

def set_hand(f):
    h = o.hand_home.copy(); h[0::4] += f; h[2::4] += f; h[3::4] += f * 0.7
    o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)

q = o.arm_q()
q, _ = ik_safe(o, [c[0], c[1], c[2] + 0.12], q)
o.d.ctrl[o.arm] = q; o.d.ctrl[o.hand] = o.hand_home.copy()
run(40 * o.env.frame_skip, "hover")
q, _ = ik_safe(o, [c[0], c[1], c[2] + a.dz], q)
o.d.ctrl[o.arm] = q
run(40 * o.env.frame_skip, "descend")
flex = a.flex
set_hand(flex)
run(80 * o.env.frame_skip, "close")
o.t._refresh_contacts()
print("close: tips=%d cube_z=%.4f" % (int(o.t.contact_tip.sum()), o.t.cube_pos()[2]))
p = o.d.site_xpos[o.wrist].copy()
for k in range(1, a.lift_cm * 10 + 1):
    q, _ = ik_safe(o, [p[0], p[1], p[2] + 0.001 * k], q)
    o.d.ctrl[o.arm] = q
    if k % 10 == 0:
        flex += a.cpc; set_hand(flex)
    run(a.per_mm * o.env.frame_skip, "lift")
run(a.hold * o.env.frame_skip, "hold")
print("final cube_z=%.4f (lift %.4f)" % (o.t.cube_pos()[2], o.t.cube_pos()[2] - c[2]))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
fps = int(1.0 / (o.env.dt * 2) + 0.5)
imageio.mimwrite(a.out, frames, fps=fps, quality=8, macro_block_size=1)
print("wrote %s frames=%d fps=%d marks=%s" % (a.out, len(frames), fps, marks[::max(1, len(marks)//8)]))
