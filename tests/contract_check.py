# -*- coding: utf-8 -*-
"""L1 接口契约自检：obs 切片 / 执行器顺序 / 动作管线 / ckpt 键 / 配置单源。

用法: python tests/contract_check.py        退出码 0 = 14/14 PASS
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from src.tasks.cube_grasp.task import PRIV_START, PRIV_END, OBS_DIM

ok = True
npass = 0
def check(name, cond, detail=""):
    global ok, npass
    cond = bool(cond)
    ok = ok and cond
    npass += int(cond)
    print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))

cfg = load_configs(["configs/cube_grasp.yaml"])
env = MujocoEnv(cfg, seed=0)
m, d, t = env.model, env.data, env.task
robot = t.robot_cfg
obs, _ = env.reset()

# ---- 1-3 维度 / 私有切片 ----
check("obs_dim", OBS_DIM == 122 == env.obs_dim, "(%d)" % env.obs_dim)
check("act_dim", env.act_dim == 26 == m.nu, "(nu=%d)" % m.nu)
check("priv_slice", (PRIV_START, PRIV_END) == (74, 84))

# ---- 4 执行器顺序 == joints 顺序 ----
jnames = list(robot["joints"])
bad = []
for i, jn in enumerate(jnames):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    tid = int(m.actuator_trnid[i, 0])
    if tid != jid:
        bad.append((i, jn, tid, jid))
check("actuator 顺序 == joints 顺序", not bad, "26/26" if not bad else str(bad[:2]))

# ---- 5-11 obs 各段对齐真实状态 ----
check("obs[0:26] == qpos", np.allclose(obs[0:26], t.joint_pos()))
check("obs[26:52] == qvel", np.allclose(obs[26:52], t.joint_vel()))
tips = np.array([d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s)]
                 for s in robot["sites"]["fingertips"]])
check("obs[52:67] == 5 指尖 pos", np.allclose(obs[52:67], tips.reshape(-1)))
check("obs[67:70] == 方块 pos", np.allclose(obs[67:70], t.cube_pos()))
check("obs[70:74] 单位四元数", abs(np.linalg.norm(obs[70:74]) - 1.0) < 1e-6)
check("obs[80:84] == 去符号 quat",
      np.allclose(obs[80:84], obs[70:74] * (1.0 if obs[70] >= 0 else -1.0)))
check("obs[84:110] == 0 (reset)", np.allclose(obs[84:110], 0.0))

# ---- 12 腕位姿 / 13 动作管线 ----
wpos, wquat = t.body_pose("wrist")
check("obs[115:122] == 腕位姿",
      np.allclose(obs[115:118], wpos) and np.allclose(obs[118:122], wquat))
q0 = t.joint_pos().copy()
t.compute_ctrl(np.ones(26))
g1 = t.ctrl_goal.copy()
t.compute_ctrl(np.zeros(26))
g0 = t.ctrl_goal.copy()
mono = np.all(g1 >= q0 - 1e-9)
check("compute_ctrl 单调 (+1 → 目标↑)", mono,
      "" if mono else "最大回落 %.2e" % float(np.min(g1 - q0)))

# ---- 14 配置单源 + ckpt 键 ----
import json, torch
run_dir = os.path.join(cfg["run"]["out_dir"], "l5_1m")
snap_p = os.path.join(run_dir, "config_snapshot.json")
ck_p = os.path.join(run_dir, "latest.pt")
sub_ok, detail = False, ""
if os.path.exists(snap_p) and os.path.exists(ck_p):
    snap = json.load(open(snap_p, encoding="utf-8"))
    ck = torch.load(ck_p, map_location="cpu")
    keys_ok = set(["model", "optimizer", "step", "iter", "cfg"]).issubset(ck.keys())
    cfg_ok = snap.get("ppo", {}).get("lr") == cfg["ppo"]["lr"] and \
             snap.get("env", {}).get("frame_skip") == cfg["env"]["frame_skip"]
    sub_ok = bool(keys_ok and cfg_ok)
    detail = "keys=%s cfg_match=%s" % (keys_ok, cfg_ok)
else:
    detail = "缺 %s 或 %s" % (snap_p, ck_p)
check("config 单源 + ckpt 键", sub_ok, detail)

print("\n%d/14 PASS%s" % (npass, "" if ok else "  <-- 有 FAIL"))
sys.exit(0 if ok else 1)
