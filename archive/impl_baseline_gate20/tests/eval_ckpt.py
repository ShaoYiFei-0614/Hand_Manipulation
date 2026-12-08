# -*- coding: utf-8 -*-
"""L4：加载 checkpoint 跑评估回合，输出抓取指标。"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from src.algorithms.module import ActorCritic

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
ap.add_argument("--stochastic", action="store_true")
ap.add_argument("--tag", default="eval")
ap.add_argument("--stage", type=int, default=0,
                help="课程档位：0=不推进（第一档系数，历史口径）；N>=1=第 N 档；-1=末档")
args = ap.parse_args()

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cfg = load_configs(args.config)
env = MujocoEnv(cfg, seed=12345)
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
    print("stage=%d (r_goal_coeff %.2f / r_contact_coeff %.2f / r_airborne_coeff %.2f / r_maxHight_coeff %.2f)"
          % (_st, env.task.rcoeff["r_goal_coeff"][_st - 1], env.task.rcoeff["r_contact_coeff"][_st - 1],
             env.task.rcoeff["r_airborne_coeff"][_st - 1], env.task.rcoeff["r_maxHight_coeff"][_st - 1]))

rows = []
for ep in range(args.episodes):
    obs, _ = env.reset()
    if args.stage:
        env.task.set_stage(_st)   # 课程由 trainer 推进，评测需要显式指定档位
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
    print("ep %2d ret %+7.2f max_h %.3f hold %.3f lift %.0f ncon %d %s"
          % (ep, ret, m["max_h"], m["hold_h"], m["ever_lift"], m["n_tip_contact"], m["failure"]))

def agg(k):
    return float(np.mean([r[k] for r in rows]))
print("\n== %s (%d eps) ==" % (args.tag, len(rows)))
print("everLift %.3f  holdEnd(mean final h) %.4f  max_h %.4f  success(max_h>0.02) %.3f  drop %.3f  ret %.2f"
      % (agg("ever_lift"), agg("hold_h"), agg("max_h"),
         float(np.mean([r["max_h"] > 0.02 for r in rows])),
         float(np.mean([r["failure"] == "cube_dropped" for r in rows])), agg("ep_return")))
