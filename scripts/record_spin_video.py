# -*- coding: utf-8 -*-
"""Record the current cube_spin policies side by side.

Left  : 6 cm cube, palm power grasp, cube_spin e2e20k/final.pt
Right : 3.5 cm cube, tripod fingertip, cube_spin_tripod tripod10k/final.pt

Rendering is actual MuJoCo physics at 25 fps (stride 2 control steps).
The overlay reports the metric used by the task: cumulative rotation around
the reset spin axis, cube z, cube contacts, palm contacts and return.
No camera pixels enter the policy; actor observation is the 82-d proprio slice.
"""
import argparse
import hashlib
import json
import os
import sys

import imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.envs.mujoco_env import MujocoEnv
from src.algorithms.module import ActorCritic


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cfg(ckpt_path):
    snap = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)),
                        "config_snapshot.json")
    if not os.path.exists(snap):
        raise FileNotFoundError("missing config_snapshot.json for %s" % ckpt_path)
    with open(snap, "r", encoding="utf-8") as f:
        return json.load(f), snap


def load_policy(ckpt_path, seed):
    cfg, snap = load_cfg(ckpt_path)
    env = MujocoEnv(cfg, seed=seed)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pcfg = cfg["ppo"]
    model = ActorCritic(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        hidden=tuple(pcfg["hidden"]),
        log_std_init=pcfg["log_std_init"],
        log_std_min=pcfg["log_std_min"],
        log_std_max=pcfg["log_std_max"],
        priv_start=int(pcfg.get("priv_start", 74)),
        priv_end=int(pcfg.get("priv_end", 84)),
        symmetric=bool(ckpt.get("symmetric", False)),
        hand_start=int(pcfg.get("hand_start", 6)),
        hand_std_gain=float(pcfg.get("hand_std_gain", 1.0)),
    )
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    return {
        "env": env,
        "model": model,
        "cfg": cfg,
        "snap": snap,
        "ckpt": os.path.abspath(ckpt_path),
        "sha": sha_file(ckpt_path),
        "step": ckpt.get("step"),
        "iter": ckpt.get("iter"),
    }


def get_font(size):
    for p in ("C:/Windows/Fonts/msyh.ttc",
              "C:/Windows/Fonts/msyhbd.ttc",
              "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_TITLE = get_font(20)
F_SUB = get_font(13)
F_PANEL = get_font(17)
F_BODY = get_font(15)
F_SMALL = get_font(12)


def make_camera(env, distance):
    cam = mujoco.MjvCamera()
    cam.azimuth = 160.0
    cam.elevation = -14.0
    cam.distance = distance
    p = env.task.cube_pos().copy()
    cam.lookat[:] = (float(p[0]), float(p[1]), 0.095)
    return cam


def panel(env, renderer, cam, title, subtitle, accent, stats):
    renderer.update_scene(env.data, camera=cam)
    rgb = renderer.render()
    img = Image.fromarray(rgb).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rectangle([0, 0, W, 104], fill=(8, 10, 14, 175))
    d.rectangle([0, 0, 5, H], fill=accent + (255,))
    d.text((14, 8), title, font=F_PANEL, fill=(255, 255, 255, 255))
    d.text((14, 32), subtitle, font=F_SMALL, fill=(190, 200, 210, 255))
    d.text((14, 51), "spin %+.1f deg   max %+.1f deg"
           % (stats["spin"], stats["max_spin"]), font=F_BODY,
           fill=accent + (255,))
    d.text((14, 73), "z %.3f m   contacts %d   palm %d"
           % (stats["z"], stats["ncon"], stats["palm"]), font=F_BODY,
           fill=(235, 238, 242, 255))
    d.text((14, H - 25), "step %d / %d   return %+.1f"
           % (stats["step"], stats["max_steps"], stats["return"]),
           font=F_SMALL, fill=(220, 225, 230, 255))

    if stats["end"]:
        d.rectangle([0, H - 52, W, H - 33], fill=(130, 20, 20, 205))
        d.text((14, H - 51), "END: %s" % stats["end"], font=F_SMALL,
               fill=(255, 235, 235, 255))
    else:
        d.rectangle([0, H - 52, W, H - 33], fill=(30, 40, 45, 170))
        d.text((14, H - 51), stats["state"], font=F_SMALL,
               fill=(210, 230, 220, 255))
    img = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(img)


def compose(left, right, title, subtitle):
    W, H = left.size
    canvas = Image.new("RGB", (W * 2, H + 50), (15, 17, 21))
    d = ImageDraw.Draw(canvas)
    d.text((16, 9), title, font=F_TITLE, fill=(245, 247, 250))
    d.text((16, 33), subtitle, font=F_SUB, fill=(165, 175, 185))
    canvas.paste(left, (0, 50))
    canvas.paste(right, (W, 50))
    d.line([(W, 50), (W, H + 50)], fill=(80, 90, 100), width=2)
    return np.asarray(canvas)


class Agent:
    def __init__(self, env, model, max_steps, stochastic=False):
        self.env = env
        self.model = model
        self.max_steps = max_steps
        self.stochastic = stochastic
        self.reset()

    def reset(self):
        self.obs, _ = self.env.reset()
        self.done = False
        self.trunc = False
        self.info = {}
        self.ret = 0.0
        self.step = 0
        self.end = ""

    def act(self):
        if self.done or self.trunc:
            return
        with torch.no_grad():
            o = torch.as_tensor(self.obs, dtype=torch.float32).unsqueeze(0)
            dist = self.model.dist(o)
            a = dist.sample() if self.stochastic else dist.mean
        self.obs, r, self.done, self.trunc, self.info = self.env.step(
            a.squeeze(0).numpy())
        self.ret += float(r)
        self.step += 1
        if self.done:
            self.end = str(self.info.get("failure") or "terminated")
        elif self.trunc:
            self.end = "episode limit"

    def stats(self):
        m = self.env.task.get_metrics()
        return {
            "spin": float(m["spin_deg"]),
            "max_spin": float(m["max_spin_deg"]),
            "z": float(m["cube_z"]),
            "ncon": int(round(float(m["ncon_cube"]))),
            "palm": int(getattr(self.env.task, "_palm_contact", 0)),
            "step": int(self.step),
            "max_steps": int(self.max_steps),
            "return": float(self.ret),
            "end": self.end,
            "state": ("RESET" if self.step == 0 else
                      ("HOLDING · stable grasp" if not self.end else "")),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/cube_spin_z1_hand2/e2e20k/final.pt")
    ap.add_argument("--tripod", default="runs/cube_spin_tripod_z1_hand2/tripod10k/final.pt")
    ap.add_argument("--out", default="runs/videos/cube_spin_status.mp4")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=420)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--probe", action="store_true", help="only print metrics; no video")
    ap.add_argument("--hold-frames", type=int, default=30)
    args = ap.parse_args()

    base = load_policy(args.base, args.seed)
    trip = load_policy(args.tripod, args.seed + 1)

    print("[video] base  ckpt=%s step=%s iter=%s sha=%s"
          % (base["ckpt"], base["step"], base["iter"], base["sha"][:16]))
    print("[video] trip  ckpt=%s step=%s iter=%s sha=%s"
          % (trip["ckpt"], trip["step"], trip["iter"], trip["sha"][:16]))
    print("[video] cfg base=%s" % base["snap"])
    print("[video] cfg trip=%s" % trip["snap"])

    a_base = Agent(base["env"], base["model"], args.max_steps, args.stochastic)
    a_trip = Agent(trip["env"], trip["model"], args.max_steps, args.stochastic)

    if args.probe:
        for i in range(1, args.max_steps + 1):
            a_base.act()
            a_trip.act()
            if i % 50 == 0 or i == 1:
                sb, st = a_base.stats(), a_trip.stats()
                print("[probe] %3d | base spin %+6.2f z %.3f ncon %2d palm %d ret %+7.1f %s"
                      % (i, sb["spin"], sb["z"], sb["ncon"], sb["palm"],
                         sb["return"], sb["end"]))
                print("[probe]     | trip spin %+6.2f z %.3f ncon %2d palm %d ret %+7.1f %s"
                      % (st["spin"], st["z"], st["ncon"], st["palm"],
                         st["return"], st["end"]))
            if a_base.end and a_trip.end:
                break
        print("[probe] final base=%s" % json.dumps(a_base.stats(), ensure_ascii=False))
        print("[probe] final trip=%s" % json.dumps(a_trip.stats(), ensure_ascii=False))
        base["env"].close()
        trip["env"].close()
        return

    renderer_base = mujoco.Renderer(base["env"].model,
                                    height=args.height, width=args.width)
    renderer_trip = mujoco.Renderer(trip["env"].model,
                                    height=args.height, width=args.width)
    cam_base = make_camera(base["env"], 0.46)
    cam_trip = make_camera(trip["env"], 0.30)

    def render_pair():
        sb, st = a_base.stats(), a_trip.stats()
        lb = panel(base["env"], renderer_base, cam_base,
                   "6 cm cube | palm power grasp",
                   "cube_spin e2e20k/final.pt | 20k PPO | axis: world z",
                   (240, 96, 72), sb)
        rt = panel(trip["env"], renderer_trip, cam_trip,
                   "3.5 cm cube | tripod fingertip",
                   "cube_spin_tripod tripod10k/final.pt | 10k PPO | axis: object x",
                   (72, 210, 190), st)
        return compose(Image.fromarray(lb), Image.fromarray(rt),
                       "Blind in-hand cube rotation - current policy status",
                       "actual MuJoCo physics | actor sees 82-d proprioception only, no camera | deterministic mean action")

    frames = []
    frames.append(render_pair())
    sample_idx = {}
    for t in range(1, args.max_steps + 1):
        a_base.act()
        a_trip.act()
        if t == 0 or t % args.stride == 0:
            frames.append(render_pair())
        if t in (1, 50, 100, 250, 400, args.max_steps):
            sample_idx[t] = frames[-1]
        if a_base.end and a_trip.end:
            break
        if t % 100 == 0:
            sb, st = a_base.stats(), a_trip.stats()
            print("[video] step %3d | base spin %+6.2f z %.3f %s | trip spin %+6.2f z %.3f %s"
                  % (t, sb["spin"], sb["z"], sb["end"] or "hold",
                     st["spin"], st["z"], st["end"] or "hold"), flush=True)

    if frames:
        for _ in range(args.hold_frames):
            frames.append(frames[-1])

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fps = int(round(1.0 / (base["env"].dt * args.stride)))
    imageio.mimwrite(out, frames, fps=fps, quality=8,
                     macro_block_size=1, codec="libx264")

    prev_dir = os.path.join(os.path.dirname(out), "cube_spin_status_frames")
    os.makedirs(prev_dir, exist_ok=True)
    for k, v in sample_idx.items():
        imageio.imwrite(os.path.join(prev_dir, "step_%04d.png" % k), v)
    imageio.imwrite(os.path.join(prev_dir, "last.png"), frames[-1])

    meta = {
        "schema": "spin_video_v1",
        "out": out,
        "frames": len(frames),
        "fps": fps,
        "stride": args.stride,
        "seed": args.seed,
        "stochastic": bool(args.stochastic),
        "note": "left=6cm palm/e2e20k final, right=3.5cm tripod/tripod10k final; actual MuJoCo; no camera in actor",
        "policies": {
            "base": {k: base[k] for k in ("ckpt", "sha", "step", "iter", "snap")},
            "tripod": {k: trip[k] for k in ("ckpt", "sha", "step", "iter", "snap")},
        },
        "episodes": {"base": a_base.stats(), "tripod": a_trip.stats()},
    }
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=True)

    print("[video] base final  %s" % json.dumps(a_base.stats(), ensure_ascii=False))
    print("[video] trip final  %s" % json.dumps(a_trip.stats(), ensure_ascii=False))
    print("[video] wrote %s frames=%d fps=%d" % (out, len(frames), fps))
    print("[video] previews %s" % prev_dir)

    base["env"].close()
    trip["env"].close()


if __name__ == "__main__":
    main()
