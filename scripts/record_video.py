# -*- coding: utf-8 -*-
"""录制评估回合视频（visual-monitor 用）。渲染每个控制步 -> 25 fps mp4。"""
import argparse, hashlib, json, os, sys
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
ap.add_argument("--config", nargs="+", default=None,
                help="不传则用 ckpt 同目录的 config_snapshot.json")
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
ap.add_argument("--stage", type=int, default=0,
                help="课程档位：0=不推进（第一档系数）；N>=1=第 N 档；-1=末档。必须在首次 reset 前生效（域随机化在 reset 里采样）")
args = ap.parse_args()

def _load_cfg(cli, ckpt_path):
    if cli:
        return load_configs(cli)
    snap = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "config_snapshot.json")
    if os.path.exists(snap):
        import json
        print("[video] 未给 --config，使用 %s" % snap)
        with open(snap, "r", encoding="utf-8") as f:
            return json.load(f)
    print("[video] 警告：没有 config_snapshot.json，退回 configs/cube_grasp.yaml")
    return load_configs(["configs/cube_grasp.yaml"])

cfg = _load_cfg(args.config, args.ckpt)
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

# SIDECAR：视频必须能自证"用了哪个 ckpt/配置/档位/回合方块参数"，否则随机化视觉结论一律 INSUFFICIENT。
def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
ckpt_sha = _sha_file(args.ckpt)
cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
snap_path = os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "config_snapshot.json")
cfg_src = ("cli:" + ",".join(args.config)) if args.config else ("snapshot:" + snap_path if os.path.exists(snap_path) else "fallback:configs/cube_grasp.yaml")
side_eps = []
stage_eff, rand_eff = 1, float(env.task._rand_scale)
print("[video] seed=%d skip=%d ckpt_sha=%s cfg_sha=%s" % (args.seed, args.skip, ckpt_sha[:16], cfg_sha[:16]))
print("[video] cfg_src=%s" % cfg_src)

if args.stage:
    _st = args.stage if args.stage > 0 else len(env.task.stage_defs)
    # 必须在任何 reset 之前设档：rand_scale 在 reset 里采样，先 reset 会让首回合用上一档幅度。
    env.task.set_stage(_st)
    stage_eff, rand_eff = int(_st), float(env.task._rand_scale)
    print("[video] stage=%d rand_scale=%.2f" % (_st, env.task._rand_scale), flush=True)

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
    _cp = env.task.cube_pos()
    _cq = env.task.cube_quat()
    _yaw = float(np.arctan2(2.0 * (_cq[0] * _cq[3] + _cq[1] * _cq[2]),
                            1.0 - 2.0 * (_cq[2] * _cq[2] + _cq[3] * _cq[3])))
    _h0, _m0 = float(env.task.cube_half), float(env.model.body_mass[env.task.cube_body]) * 1000.0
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
    print("ep%d max_h=%.3f hold=%.3f lift=%d half=%.4f mass=%.1fg x %.4f y %.4f yaw %+6.3f %s"
          % (ep, m["max_h"], m["hold_h"], m["ever_lift"], env.task.cube_half,
             float(env.model.body_mass[env.task.cube_body]) * 1000.0,
             _cp[0], _cp[1], _yaw, info.get("failure", "")))
    side_eps.append({"ep": ep, "half": _h0, "mass_g": _m0, "cx": float(_cp[0]), "cy": float(_cp[1]),
                     "yaw": _yaw, "max_h": float(m["max_h"]), "hold_h": float(m["hold_h"]),
                     "ever_lift": float(m["ever_lift"]), "n_tip_contact": float(m["n_tip_contact"]),
                     "failure": info.get("failure", "")})

fps = int(1.0 / (env.dt * args.stride) + 0.5)
imageio.mimwrite(args.out, frames, fps=fps, quality=8, macro_block_size=1)
print("wrote %s  frames=%d fps=%d" % (args.out, len(frames), fps))
side = {"schema": "video_sidecar_v1", "out": os.path.abspath(args.out), "frames": len(frames), "fps": fps,
        "ckpt": os.path.abspath(args.ckpt), "ckpt_sha256": ckpt_sha, "ckpt_step": ckpt.get("step"),
        "ckpt_iter": ckpt.get("iter"), "cfg_src": cfg_src, "cfg_sha256": cfg_sha,
        "seed": args.seed, "skip": args.skip, "stochastic": bool(args.stochastic), "stride": args.stride,
        "stage_requested": int(args.stage), "stage_effective": int(stage_eff),
        "rand_scale_effective": float(rand_eff), "episodes": side_eps}
side_path = os.path.abspath(args.out) + ".json"
with open(side_path, "w", encoding="utf-8") as f:
    json.dump(side, f, ensure_ascii=False, indent=2, sort_keys=True)
print("wrote sidecar %s" % side_path)
