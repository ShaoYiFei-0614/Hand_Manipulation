"""v2（掌心朝前 / 手指朝下）安装下测试抓取：腕放在方块后方 4cm、高 10cm，闭合手指再抬腕。"""
import itertools
import numpy as np, mujoco
from scripts.oracle_grasp2 import Oracle, load_cfg

cfg = load_cfg(["configs/cube_grasp.yaml"])
cfg["env"]["model_path"] = "model/scene/arm_hand_v2.xml"
o = Oracle(cfg)
print("v2 home tips", np.round([o.d.site_xpos[mujoco.mj_name2id(o.m, mujoco.mjtObj.mjOBJ_SITE, n)]
      for n in ["r_index_finger_tip","r_middle_finger_tip","r_pinky_tip"]], 3))
for back, hz, flex in itertools.product([0.03, 0.045, 0.06], [0.09, 0.11], [0.3, 0.6]):
    o.reset(0); c = o.cube0.copy(); q0 = o.arm_q()
    q, e = o.ik([c[0] - back, c[1], c[2] + hz], q0)
    h = o.hand_home.copy(); h[0::4] += flex; h[2::4] += flex; h[3::4] += flex*0.7
    o.d.ctrl[o.arm] = q; o.d.ctrl[o.hand] = np.clip(h, o.hand_lows, o.hand_highs)
    mujoco.mj_step(o.m, o.d, nstep=70*o.env.frame_skip)
    o.t._refresh_contacts(); tips = int(o.t.contact_tip.sum()); zc = float(o.t.cube_pos()[2])
    q2, _ = o.ik([c[0] - back, c[1], c[2] + hz + 0.08], q)
    o.d.ctrl[o.arm] = q2
    mujoco.mj_step(o.m, o.d, nstep=90*o.env.frame_skip)
    o.t._refresh_contacts(); ze = float(o.t.cube_pos()[2])
    print("back%.3f hz%.2f flex%.1f ik%.4f tips%d z_close%+.4f lift%+.4f" % (
        back, hz, flex, e, tips, zc-c[2], ze-c[2]), flush=True)
