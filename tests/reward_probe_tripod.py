# -*- coding: utf-8 -*-
"""cube_spin_tripod L2：几何/reset/轴/奖励项。"""
import os
import sys

import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.envs.mujoco_env import MujocoEnv  # noqa: E402
from src.utils.config import load_configs  # noqa: E402
from src.tasks.cube_spin.task import quat_to_mat, mat_to_quat  # noqa: E402


def main():
    cfg = load_configs(["configs/cube_spin.yaml", "configs/cube_spin_tripod.yaml"])
    env = MujocoEnv(cfg, seed=0)
    t = env.task
    obs, info = env.reset()
    assert env.obs_dim == 95 and env.act_dim == 20
    assert abs(float(t.cube_half) - 0.0175) < 1e-12, t.cube_half
    for g in t.cube_geoms:
        assert np.allclose(env.model.geom_size[g], [0.0175] * 3, atol=1e-12), env.model.geom_size[g]
    assert abs(float(env.model.body_mass[t.cube_body]) - 0.0099248) < 1e-9, env.model.body_mass[t.cube_body]
    assert t.spin_axis_mode == "object_x"
    assert np.allclose(t.spin_axis, t._R0[:, 0], atol=1e-12), (t.spin_axis, t._R0[:, 0])
    assert t._palm_contact == 0, t._palm_contact
    assert float(t.finger_force.sum()) > 1.0, t.finger_force
    assert t._ncon_cube >= 3, t._ncon_cube

    # 5° 绕方块本体系 x（reset 时的世界轴）应只产生 along 分量
    q0 = t.cube_quat().copy()
    R0 = quat_to_mat(q0)
    axis = t.spin_axis.copy()
    ang = np.deg2rad(5.0)
    qa = np.array([np.cos(ang / 2.0), np.sin(ang / 2.0) * axis[0],
                   np.sin(ang / 2.0) * axis[1], np.sin(ang / 2.0) * axis[2]])
    R1 = quat_to_mat(qa) @ R0
    q1 = mat_to_quat(R1)
    env.data.qpos[t.cube_qadr + 3:t.cube_qadr + 7] = q1
    mujoco.mj_forward(env.model, env.data)
    t._refresh_contacts()
    along5 = float(t._step_spin)
    off5 = float(t._step_off)
    assert abs(abs(along5) - 1.7453292519943295) < 2e-6, along5
    assert abs(off5) < 1e-6, off5

    # reset 后的零动作：不应滑落，奖励逐项可加
    obs, info = env.reset()
    c0 = t.cube_pos().copy()
    drift = 0.0
    for i in range(60):
        obs, r, done, trunc, info = env.step(np.zeros(20))
        drift = float(np.linalg.norm(t.cube_pos() - c0))
        terms = info.get("reward_terms", {})
        one = float(sum(info.get("reward_one_time", {}).values()))
        eff = float(np.clip(sum(terms.values()), -t.reward_clip, t.reward_clip)) + one
        assert abs(eff - r) < 1e-6, (i, eff, r)
        assert np.isfinite(obs).all() and np.isfinite(r)
        if done or trunc:
            break
    assert drift < 0.02, drift
    assert t.cube_pos()[2] > 0.04, t.cube_pos()
    print("[tripod] PASS half=%.4f mass=%.6f palm=%d ncon=%d force_sum=%.2f"
          % (t.cube_half, env.model.body_mass[t.cube_body], t._palm_contact, t._ncon_cube,
             float(t.finger_force.sum())))
    print("[tripod] spin_axis=%s along5deg=%.6f off=%.6f drift=%.4f z=%.4f"
          % (np.round(axis, 4), along5, off5, drift, t.cube_pos()[2]))
    env.close()


if __name__ == "__main__":
    main()
