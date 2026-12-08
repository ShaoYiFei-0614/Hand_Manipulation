# -*- coding: utf-8 -*-
import numpy as np, mujoco
m = mujoco.MjModel.from_xml_path("wuji-description/hand2/hand2_2/body/mjcf/right.xml")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
tip = d.site_xpos[m.site("r_index_finger_tip").id].copy()
wrist = d.xpos[m.body("r_wrist").id].copy()
print("tip0", np.round(tip,4), "wrist", np.round(wrist,4), "delta", np.round(tip-wrist,4))
# flex index pip
j = m.joint("r_index_finger_pip")
d.qpos[j.qposadr[0]] = 1.5
mujoco.mj_forward(m, d)
tip1 = d.site_xpos[m.site("r_index_finger_tip").id].copy()
print("tip flexed", np.round(tip1,4), "move", np.round(tip1-tip,4))
# thumb tip
print("thumb tip", np.round(d.site_xpos[m.site("r_thumb_tip").id],4))
print("pinky tip", np.round(d.site_xpos[m.site("r_pinky_tip").id],4))
for nm in ["r_thumb_proximal","r_index_finger_proximal","r_middle_finger_proximal","r_ring_finger_proximal","r_pinky_proximal"]:
    print(nm, np.round(d.xpos[m.body(nm).id],4))
print("imu site", np.round(d.site_xpos[m.site("r_wrist_imu_frame").id],4), "quat", np.round(d.site_xquat[m.site("r_wrist_imu_frame").id],4))
