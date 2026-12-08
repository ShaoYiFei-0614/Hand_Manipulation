# -*- coding: utf-8 -*-
"""Compose model/scene/arm_hand.xml from unitree_z1 + WUJI Hand2 beta2 (right).

Reproducible: run  python scripts/build_model.py
"""
import copy
import os
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Z1_XML = os.path.join(ROOT, "mujoco_menagerie", "unitree_z1", "z1.xml")
HAND_XML = os.path.join(ROOT, "wuji-description", "hand2", "hand2_2", "body", "mjcf", "right.xml")
OUT = os.environ.get("ARM_HAND_OUT") or os.path.join(ROOT, "model", "scene", "arm_hand.xml")

Z1_MESH_DIR = "mujoco_menagerie/unitree_z1/assets"
HAND_MESH_DIR = "wuji-description/hand2/hand2_2/body/meshes/right"

# hand mount: link06 flange is at +x 0.051; rotate hand so fingers point +x and palm faces -z
MOUNT_POS = "0.051 0 0"
MOUNT_QUAT = os.environ.get("HAND_MOUNT_QUAT", "0.5 -0.5 -0.5 0.5")

# joint2 取 2.26 而非描述.txt 的 2.33：2.33 时 home 指尖 z=0.046–0.065，
# 与方块顶面 0.06 相交，40 次 reset 有 8 次手-方块初始穿透（最深 1.7 cm）。
# 上抬 0.07 rad ≈ 指尖整体抬高 2.7 cm，实测初始穿透 0/40。
HOME_ARM = [0.0, 2.26, -0.83, -1.50, 0.0, 0.0]
HOME_HAND = [0.32, -1.13, 0.87, 0.00,
             0.69, -0.12, 1.07, 0.00,
             0.84, -0.00, 0.68, 0.00,
             0.69, 0.08, 0.85, 0.00,
             0.63, 0.37, 0.96, 0.00]


def fnum(v):
    return "%.17g" % v


def main():
    z1_root = ET.parse(Z1_XML).getroot()
    hand_root = ET.parse(HAND_XML).getroot()

    z1_world = z1_root.find("worldbody")
    z1_body = z1_world.find("body")
    z1_act = z1_root.find("actuator")

    hand_world = hand_root.find("worldbody")
    mount = hand_world.find("body")

    root = ET.Element("mujoco", {"model": "z1_wuji_hand2_2"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "../..", "autolimits": "true"})
    ET.SubElement(root, "option", {"timestep": "0.002", "integrator": "implicitfast"})

    # ---- defaults ----
    defaults = ET.SubElement(root, "default")
    z1_defaults = z1_root.find("default")
    for d in z1_defaults:
        defaults.append(copy.deepcopy(d))
    # hand class: armature from hand model
    hand_def = ET.SubElement(defaults, "default", {"class": "hand"})
    ET.SubElement(hand_def, "joint", {"armature": "0.0002", "damping": "0"})

    # ---- assets ----
    asset = ET.SubElement(root, "asset")
    for m in z1_root.find("asset"):
        name = os.path.splitext(os.path.basename(m.get("file")))[0]
        ET.SubElement(asset, "mesh", {"name": name, "file": Z1_MESH_DIR + "/" + os.path.basename(m.get("file"))})
    hand_asset = hand_root.find("asset")
    for m in hand_asset.findall("mesh"):
        ET.SubElement(asset, "mesh", {"name": m.get("name"), "file": HAND_MESH_DIR + "/" + m.get("file")})
    for mat in hand_asset.findall("material"):
        asset.append(copy.deepcopy(mat))
    ET.SubElement(asset, "texture", {"name": "grid", "type": "2d", "builtin": "checker",
                                     "rgb1": "0.2 0.3 0.4", "rgb2": "0.1 0.2 0.3", "width": "512", "height": "512"})
    ET.SubElement(asset, "material", {"name": "grid", "texture": "grid", "texrepeat": "10 10",
                                      "reflectance": "0.1"})
    ET.SubElement(asset, "material", {"name": "cube_mat", "rgba": "0.9 0.35 0.1 1"})

    # ---- world ----
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", {"pos": "0 0 1.5", "dir": "0 0 -1", "directional": "true"})
    ET.SubElement(world, "geom", {"name": "floor", "type": "plane", "size": "2 2 0.05",
                                  "material": "grid", "friction": "0.6 0.005 0.0001"})

    arm = copy.deepcopy(z1_body)
    # attach hand to link06
    link06 = None
    for b in arm.iter("body"):
        if b.get("name") == "link06":
            link06 = b
    assert link06 is not None
    hand = copy.deepcopy(mount)
    hand.set("childclass", "hand")
    hand.set("pos", MOUNT_POS)
    hand.set("quat", MOUNT_QUAT)
    link06.append(hand)
    world.append(arm)

    # ---- cube ----
    cube = ET.SubElement(world, "body", {"name": "cube", "pos": "0.55 0 0.03"})
    ET.SubElement(cube, "freejoint", {"name": "cube_free"})
    ET.SubElement(cube, "geom", {"name": "cube_geom", "type": "box", "size": "0.03 0.03 0.03",
                                 "mass": "0.05", "condim": "6", "friction": "0.6 0.05 0.0005",
                                 "material": "cube_mat", "rgba": "0.9 0.35 0.1 1"})

    # ---- contact excludes (from hand) ----
    hc = hand_root.find("contact")
    contact = ET.SubElement(root, "contact")
    for e in hc:
        contact.append(copy.deepcopy(e))

    # ---- actuators: 6 arm, then 20 hand ----
    act = ET.SubElement(root, "actuator")
    for a in z1_act:
        j = a.get("joint")
        lo, hi = None, None
        for jt in arm.iter("joint"):
            if jt.get("name") == j:
                lo, hi = jt.get("range").split()
        ET.SubElement(act, "position", {"name": a.get("name"), "joint": j, "kp": "1000", "kv": "10",
                                        "ctrlrange": "%s %s" % (lo, hi)})
    for a in hand_root.find("actuator"):
        ET.SubElement(act, "position", {"name": a.get("name"), "joint": a.get("joint"),
                                        "kp": a.get("kp"), "kv": a.get("kv"),
                                        "ctrlrange": a.get("ctrlrange"), "forcerange": a.get("forcerange")})

    # ---- keyframe home (26 qpos + 26 ctrl) ----
    qpos = HOME_ARM + HOME_HAND
    kf = ET.SubElement(root, "keyframe")
    ET.SubElement(kf, "key", {"name": "home",
                              "qpos": " ".join(fnum(v) for v in qpos),
                              "ctrl": " ".join(fnum(v) for v in qpos)})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ET.indent(root, space="  ")
    tree = ET.ElementTree(root)
    tree.write(OUT, encoding="utf-8", xml_declaration=False)
    print("wrote", OUT)
    print("actuators:", len(act), "hand meshes:", len(hand_asset.findall("mesh")))


if __name__ == "__main__":
    main()
