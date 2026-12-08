# -*- coding: utf-8 -*-
"""bc_replay：把示范动作序列在新环境逐步回放，检验标签是否仍能抬起方块。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv

def main():
    cfg = load_configs(["configs/cube_grasp.yaml"])
    MASS = float(os.environ.get("MASS", "1.0"))
    d = np.load(".tmp/bc_demos.npz")
    ids = sorted(int(k[3:]) for k in d.files if k.startswith("obs") and k[3:].isdigit())
    print("demos:", ids)
    for i in ids:
        seed, dz, f0, ml = d["meta%d" % i]
        act = d["act%d" % i]
        env = MujocoEnv(cfg, seed=0)
        env.task.set_cube_mass_scale(MASS)   # mj_setConst 会把 qpos 复位，必须先改质量再 reset
        env.task.rng = np.random.RandomState(int(seed))
        env.reset()
        task = env.task
        mh = 0.0; tips_max = 0
        for a in act:
            _o, _r, done, trunc, _i = env.step(a)
            mh = max(mh, float(task.cube_min_corner_z()))
            tips_max = max(tips_max, int(task.contact_tip.sum()))
            if done or trunc:
                break
        print("demo %d seed %d dz %.3f f0 %.2f: demo max_lift %.4f -> replay max_h %.4f tips_max %d"
              % (i, seed, dz, f0, ml, mh, tips_max), flush=True)

if __name__ == "__main__":
    main()
