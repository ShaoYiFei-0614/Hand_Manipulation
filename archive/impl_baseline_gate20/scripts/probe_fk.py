# -*- coding: utf-8 -*-
import numpy as np, mujoco
m = mujoco.MjModel.from_xml_path("model/scene/arm_hand.xml")
d = mujoco.MjData(m)
print("nq=%d nv=%d nu=%d nbody=%d ngeom=%d nsite=%d" % (m.nq, m.nv, m.nu, m.nbody, m.ngeom, m.nsite))
print("timestep", m.opt.timestep, "integrator", m.opt.integrator)
print("nu names:", [m.actuator(i).name for i in range(m.nu)])
print("sites:", [m.site(i).name for i in range(m.nsite)])
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
print("--- home pose ---")
for nm in ["link06", "r_mount", "r_wrist"]:
    b = m.body(nm)
    print(nm, np.round(d.xpos[b.id], 4), np.round(d.xquat[b.id], 4))
tips = ["r_thumb_tip", "r_index_finger_tip", "r_middle_finger_tip", "r_ring_finger_tip", "r_pinky_tip"]
P = np.stack([d.site_xpos[m.site(n).id] for n in tips])
print("fingertips:\n", np.round(P, 4), "mean", np.round(P.mean(0), 4))
cube = d.body("cube")
print("cube", np.round(d.xpos[cube.id], 4))
print("dist tip->cube center", np.round(np.linalg.norm(P - d.xpos[cube.id], axis=1), 4))
print("ncon at home", d.ncon)
print("total mass", m.body_subtreemass[1])
print("hand subtree mass", round(float(sum(m.body_mass[i] for i in range(m.nbody) if m.body(i).name.startswith("r_"))), 4))
