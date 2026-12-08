
import mujoco, json
m = mujoco.MjModel.from_xml_path("model/scene/arm_hand.xml")
d = mujoco.MjData(m)
out = {"nq": m.nq, "nv": m.nv, "nu": m.nu, "nbody": m.nbody}
out["joints"] = [[m.joint(i).name, float(m.joint(i).range[0]), float(m.joint(i).range[1])] for i in range(m.njnt)]
out["actuators"] = [[m.actuator(i).name, [float(x) for x in m.actuator(i).ctrlrange]] for i in range(m.nu)]
out["sites"] = [m.site(i).name for i in range(m.nsite)]
bodies = [m.body(i).name for i in range(m.nbody)]
out["hand_bodies"] = [b for b in bodies if b.startswith("r_")]
out["other_bodies"] = [b for b in bodies if not b.startswith("r_") and b not in ("world","link00","link01","link02","link03","link04","link05","link06")]
print(json.dumps(out, ensure_ascii=False))
