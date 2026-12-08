# -*- coding: utf-8 -*-
"""cube_spin_palmup L2：掌心朝上 reset 几何、接触、旋转轴与 500 步零动作稳定性。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.envs.mujoco_env import MujocoEnv  # noqa: E402
from src.utils.config import load_configs  # noqa: E402


def main():
    cfg = load_configs(["configs/cube_spin.yaml", "configs/cube_spin_palmup.yaml"])
    env = MujocoEnv(cfg, seed=2026)
    obs, info = env.reset()
    t = env.task
    cube0 = t.cube_pos().copy()
    palm_n = int(t._palm_contact)
    ncon = int(t._ncon_cube)
    fingers = int(np.sum(t.contact_any > 0.5))
    print("[palmup] obs=%d act=%d cube0=%s palm=%d ncon=%d fingers=%d" % (
        env.obs_dim, env.act_dim, np.round(cube0, 4), palm_n, ncon, fingers))
    print("[palmup] axis=%s R0_det=%.4f" % (np.round(t.spin_axis, 4),
                                              float(np.linalg.det(t._R0))))
    assert env.obs_dim == 95 and env.act_dim == 20
    assert cube0[2] > 0.20, cube0
    assert ncon >= 10, ncon
    assert palm_n >= 2, palm_n
    assert fingers >= 4, fingers
    assert np.allclose(t.spin_axis, [0.0, 0.0, 1.0]), t.spin_axis
    assert abs(float(np.linalg.det(t._R0)) - 1.0) < 1e-6

    done = False
    trunc = False
    for i in range(500):
        obs, r, done, trunc, info = env.step(np.zeros(20, dtype=np.float64))
        assert np.isfinite(obs).all() and np.isfinite(r), i
        if done:
            break
    drift = float(np.linalg.norm(t.cube_pos() - cube0))
    met = t.get_metrics()
    print("[palmup] zero 500: done=%s trunc=%s drift=%.4f z=%.4f ncon=%d palm=%d spin=%.2f" % (
        done, trunc, drift, met["cube_z"], t._ncon_cube, t._palm_contact, met["spin_deg"]))
    print("[palmup] terms=%s" % {k: round(v, 4) for k, v in info.get("reward_terms", {}).items()})
    assert not done, info.get("failure")
    assert drift < 0.02, drift
    assert met["cube_z"] > 0.20, met["cube_z"]
    env.close()
    print("[palmup] PASS")


if __name__ == "__main__":
    main()
