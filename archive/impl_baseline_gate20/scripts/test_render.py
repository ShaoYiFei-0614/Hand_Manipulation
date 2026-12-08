
import os, sys, numpy as np
sys.path.insert(0, ".")
os.environ.setdefault("MUJOCO_GL", "wgl")
import mujoco
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv
from PIL import Image
cfg = load_configs(["configs/cube_grasp.yaml"])
env = MujocoEnv(cfg, seed=0)
env.reset()
r = mujoco.Renderer(env.model, height=480, width=640)
cam0 = mujoco.MjvCamera()
cam0.lookat[:] = (0.5, 0.0, 0.08); cam0.distance = 0.5; cam0.azimuth = 160; cam0.elevation = -12
r.update_scene(env.data, camera=cam0)
img = r.render()
print("img", img.shape, img.dtype)
os.makedirs("runs/frames", exist_ok=True)
Image.fromarray(img).save("runs/frames/home.png")
print("saved runs/frames/home.png")
cam = mujoco.MjvCamera()
cam.lookat[:] = (0.5, 0.0, 0.10); cam.distance = 0.55; cam.azimuth = 135; cam.elevation = -18
r.update_scene(env.data, camera=cam)
Image.fromarray(r.render()).save("runs/frames/home_iso.png")
print("saved home_iso.png")
