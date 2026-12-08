# -*- coding: utf-8 -*-
"""L4：加载 checkpoint 跑评估回合，输出抓取指标。"""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from src.algorithms.module import ActorCritic

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--config", nargs="+", default=None,
                help="不传则用 ckpt 同目录的 config_snapshot.json（handa/demo1 等 overlay 不会被漏掉）")
ap.add_argument("--stochastic", action="store_true")
ap.add_argument("--tag", default="eval")
ap.add_argument("--seed", type=int, default=12345, help="环境种子（默认 12345=历史口径；配对评测需同 seed 同显式 --config）")
ap.add_argument("--axis", default="", help="本次评测的随机化轴标签（nominal/full/pos_yaw/size_only/mass_only），只用于日志")
ap.add_argument("--stage", type=int, default=0,
                help="课程档位：0=不推进（第一档系数，历史口径）；N>=1=第 N 档；-1=末档")
args = ap.parse_args()

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def _load_cfg(cli, ckpt_path):
    """显式 --config 优先；否则读 ckpt 同目录的 config_snapshot.json（训练时的合并配置）。"""
    if cli:
        return load_configs(cli)
    snap = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "config_snapshot.json")
    if os.path.exists(snap):
        import json
        print("[eval] 未给 --config，使用 %s" % snap)
        with open(snap, "r", encoding="utf-8") as f:
            return json.load(f)
    print("[eval] 警告：没有 config_snapshot.json，退回 configs/cube_grasp.yaml（overlay 会丢）")
    return load_configs(["configs/cube_grasp.yaml"])

cfg = _load_cfg(args.config, args.ckpt)
def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
ckpt_sha = _sha_file(args.ckpt)
snap = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "config_snapshot.json")
cfg_src = ("cli:" + ",".join(args.config)) if args.config else ("snapshot:" + snap if os.path.exists(snap) else "fallback:configs/cube_grasp.yaml")
print("[eval] seed=%d axis=%s cfg_sha=%s ckpt_sha=%s" % (args.seed, args.axis or "-", cfg_sha[:16], ckpt_sha[:16]))
print("[eval] cfg_src=%s" % cfg_src)
env = MujocoEnv(cfg, seed=args.seed)
ckpt = torch.load(args.ckpt, map_location="cpu")
sd = ckpt.get("model", ckpt)
model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim,
                    hidden=tuple(cfg["ppo"]["hidden"]),
                    log_std_init=cfg["ppo"]["log_std_init"],
                    log_std_min=cfg["ppo"]["log_std_min"],
                    log_std_max=cfg["ppo"]["log_std_max"],
                    # 旧 ckpt 没有该字段 -> 默认非对称 112，与历史实验一致
                    symmetric=bool(ckpt.get("symmetric", False)))
model.load_state_dict(sd)
model.eval()
print("step=%s iter=%s" % (ckpt.get("step"), ckpt.get("iter")))
if args.stage:
    _st = args.stage if args.stage > 0 else len(env.task.stage_defs)
    # 必须在第一次 reset 之前设档：域随机化（rand_scale）在 reset 里采样，先 reset 再 set_stage
    # 会让首回合用上一档的随机幅度（robust1 评测尤其明显）。
    env.task.set_stage(_st)
    print("stage=%d (r_goal_coeff %.2f / r_contact_coeff %.2f / r_airborne_coeff %.2f / r_maxHight_coeff %.2f / rand_scale %.2f)"
          % (_st, env.task.rcoeff["r_goal_coeff"][_st - 1], env.task.rcoeff["r_contact_coeff"][_st - 1],
             env.task.rcoeff["r_airborne_coeff"][_st - 1], env.task.rcoeff["r_maxHight_coeff"][_st - 1],
             env.task._rand_scale))

rows = []
for ep in range(args.episodes):
    obs, _ = env.reset()
    _cp = env.task.cube_pos()
    _cq = env.task.cube_quat()
    _yaw = float(np.arctan2(2.0 * (_cq[0] * _cq[3] + _cq[1] * _cq[2]),
                            1.0 - 2.0 * (_cq[2] * _cq[2] + _cq[3] * _cq[3])))
    _h0, _m0 = float(env.task.cube_half), float(env.model.body_mass[env.task.cube_body]) * 1000.0
    done = trunc = False
    ret = 0.0
    while not (done or trunc):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            d = model.dist(o)
            a = d.sample() if args.stochastic else d.mean
        obs, r, done, trunc, info = env.step(a.squeeze(0).numpy())
        ret += r
    m = env.task.get_metrics()
    m["ep_return"] = ret
    m["failure"] = info.get("failure", "")
    rows.append(m)
    print("ep %2d ret %+7.2f max_h %.3f hold %.3f lift %.0f ncon %d half %.4f mass %.1fg x %.4f y %.4f yaw %+6.3f h0 %.4f m0 %.1f %s"
          % (ep, ret, m["max_h"], m["hold_h"], m["ever_lift"], m["n_tip_contact"],
             env.task.cube_half, float(env.model.body_mass[env.task.cube_body]) * 1000.0,
             _cp[0], _cp[1], _yaw, _h0, _m0, m["failure"]))

def agg(k):
    return float(np.mean([r[k] for r in rows]))
print("\n== %s (%d eps) ==" % (args.tag, len(rows)))
print("everLift %.3f  holdEnd(mean final h) %.4f  max_h %.4f  success(max_h>0.02) %.3f  drop %.3f  ret %.2f"
      % (agg("ever_lift"), agg("hold_h"), agg("max_h"),
         float(np.mean([r["max_h"] > 0.02 for r in rows])),
         float(np.mean([r["failure"] == "cube_dropped" for r in rows])), agg("ep_return")))
