# -*- coding: utf-8 -*-
"""录制评估回合视频（visual-monitor 用）。渲染每个控制步 -> 25 fps mp4。"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import imageio
import torch
import mujoco
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from src.algorithms.module import ActorCritic

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", default="runs/videos/eval.mp4")
ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--seed", type=int, default=12345)
ap.add_argument("--stochastic", action="store_true")
ap.add_argument("--stride", type=int, default=2, help="每 N 个控制步取一帧（2 -> 25fps）")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--azimuth", type=float, default=160.0)
ap.add_argument("--elevation", type=float, default=-14.0)
ap.add_argument("--distance", type=float, default=0.55)
ap.add_argument("--skip", type=int, default=0, help="先丢弃 N 个回合（对齐 eval 的回合序号）")
args = ap.parse_args()

cfg = load_configs(args.config)
env = MujocoEnv(cfg, seed=args.seed)
ckpt = torch.load(args.ckpt, map_location="cpu")
model = ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim,
                    hidden=tuple(cfg["ppo"]["hidden"]),
                    log_std_init=cfg["ppo"]["log_std_init"],
                    log_std_min=cfg["ppo"]["log_std_min"],
                    log_std_max=cfg["ppo"]["log_std_max"],
                    symmetric=bool(ckpt.get("symmetric", False)))
model.load_state_dict(ckpt.get("model", ckpt))
model.eval()

renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
cam = mujoco.MjvCamera()
cam.azimuth = args.azimuth
cam.elevation = args.elevation
cam.distance = args.distance

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
frames = []
for _ in range(args.skip):
    obs, _ = env.reset()
    d_ = False
    while not d_:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            ad = model.dist(o)
            a = ad.mean
        obs, r, d_, tr_, info = env.step(a.squeeze(0).numpy())
        if d_ or tr_:
            break
for ep in range(args.episodes):
    obs, _ = env.reset()
    done = trunc = False
    k = 0
    while not (done or trunc):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            d = model.dist(o)
            a = d.sample() if args.stochastic else d.mean
        obs, r, done, trunc, info = env.step(a.squeeze(0).numpy())
        if k % args.stride == 0:
            p = env.task.cube_pos()
            cam.lookat[:] = (0.52, 0.0, 0.09)
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render())
        k += 1
    m = env.task.get_metrics()
    print("ep%d max_h=%.3f hold=%.3f lift=%d ret=%.1f %s"
          % (ep, m["max_h"], m["hold_h"], m["ever_lift"], 0.0, info.get("failure", "")))

fps = int(1.0 / (env.dt * args.stride) + 0.5)
imageio.mimwrite(args.out, frames, fps=fps, quality=8, macro_block_size=1)
print("wrote %s  frames=%d fps=%d" % (args.out, len(frames), fps))
