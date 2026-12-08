# -*- coding: utf-8 -*-
"""L2：cube_spin 奖励逐项手算 + 自旋增量 + actor/critic 切片。"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mujoco
from src.utils.config import load_configs
from src.envs.mujoco_env import MujocoEnv


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    cfg = load_configs(["configs/cube_spin.yaml"])
    env = MujocoEnv(cfg, seed=0)
    t = env.task
    assert env.obs_dim == 95 and env.act_dim == 20
    assert int(cfg["ppo"]["priv_start"]) == 82 and int(cfg["ppo"]["priv_end"]) == 95

    # 1) spin_delta 与 WM-Craftnet 同口径：沿轴增量 * 20
    from src.tasks.cube_spin.task import spin_delta
    along, off = spin_delta(np.eye(3), rot_z(np.pi / 2), np.array([0.0, 0.0, 1.0]))
    print("[1] z 90deg along=%.6f off=%.6f" % (along, off))
    assert close(along, np.pi / 2 * 20.0, 1e-6) and close(off, 0.0, 1e-6)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    along, off = spin_delta(np.eye(3), rx, np.array([0.0, 0.0, 1.0]))
    print("[1] x 90deg along=%.6f off=%.6f" % (along, off))
    assert close(along, 0.0, 1e-6) and close(off, np.pi / 2 * 20.0, 1e-6)

    # 2) reset 后单步奖励逐项手算
    obs, info = env.reset()
    actor = obs[:82]
    assert np.allclose(actor, obs[:82]) and not np.any(np.isnan(actor))
    print("[2] actor=%d critic=%d" % (len(actor), len(obs)))
    obs, r, done, trunc, info = env.step(np.zeros(20))
    terms = info["reward_terms"]
    q = t.joint_pos(); qh = q[6:]; R = t.cube_quat()
    tau = env.data.actuator_force[t.act_ids[6:]]
    tips = t.site_positions_matrix("fingertips")
    dist = np.linalg.norm(tips - t.cube_pos(), axis=1)
    nd = np.maximum(dist - t.distance_deadzone, 0.0) / t.distance_width
    gate = 1.0 if t._ncon_cube >= t.spin_min_contacts else 0.0
    manual = {
        "spin": t.spin_coef * gate * float(np.clip(t._step_spin, -6.28, t.spin_max_rate)),
        "axis_dev": -t.axis_dev_coef * float(t._step_off ** 2),
        "vel": t.vel_coef * float(np.linalg.norm(t.cube_vel()[0])),
        "contact": t.contact_coef * float(np.clip(t.contact_any.sum(), 0.0, 5.0)),
        "dist": -t.finger_coef * float(np.clip(nd * nd, 0.0, 1.0).mean()),
        "torque": t.torque_coef * float(np.sum(tau * tau)),
        "work": t.work_coef * float(np.sum(np.abs(tau) * np.abs(t.joint_vel()[6:]))),
        "action": t.action_coef * float(np.sum(np.zeros(20) ** 2)),
        "control": t.control_coef * float(np.linalg.norm(t._ctrl_goal[6:] - qh)),
        "hand_pose": t.hand_pose_coef * float(np.exp(-float(np.sum((qh - t._pose_ref) ** 2)))),
        "obj_pos": -t.obj_pos_coef * float(np.sum((t.cube_pos() - t._p0) ** 2)),
        "finger_force": -t.finger_force_coef * float(
            np.exp(t.finger_force_alpha * float(np.mean(np.maximum(t.finger_force - t.finger_force_thresh, 0.0)))) - 1.0),
        "palm": -t.palm_contact_coef * float(t._palm_contact),
    }
    print("[2] terms   ", {k: round(v, 6) for k, v in terms.items()})
    print("[2] manual  ", {k: round(v, 6) for k, v in manual.items()})
    for k, v in manual.items():
        assert close(terms[k], v, 1e-7), (k, terms[k], v)
    eff = float(np.clip(sum(terms.values()), -t.reward_clip, t.reward_clip)) + float(
        sum(info.get("reward_one_time", {}).values()))
    print("[2] r=%.6f eff=%.6f one_time=%s" % (r, eff, info.get("reward_one_time")))
    assert close(r, eff, 1e-6)

    # 3) 接触门：无接触时 spin=0
    t._ncon_cube = 0; t._step_spin = 3.0
    _, terms0 = t.compute_reward(np.zeros(20), np.zeros(20), False, False)
    print("[3] gate spin=%.6f (ncon=0)" % terms0["spin"])
    assert close(terms0["spin"], 0.0)

    # 4) 方块绕 spin_axis 转 5 度：spin 项 = 1.0 * (5deg -> 1.745)
    env.reset(); t = env.task
    from src.tasks.cube_spin.task import quat_to_mat, mat_to_quat
    R0 = quat_to_mat(t.cube_quat()); t._prev_R = R0.copy()
    a = np.deg2rad(5.0)
    qn = mat_to_quat(rot_z(a) @ R0)
    t.data.qpos[t.cube_qadr + 3:t.cube_qadr + 7] = qn
    mujoco.mj_forward(env.model, t.data)
    t._refresh_contacts()
    _, terms5 = t.compute_reward(np.zeros(20), np.zeros(20), False, False)
    print("[4] spin5=%.6f step_spin=%.6f" % (terms5["spin"], t._step_spin))
    assert close(terms5["spin"], 1.0 * np.clip(np.deg2rad(5.0) * 20.0, -6.28, 2.0), 1e-6)

    env.close()
    print("[probe] PASS")


if __name__ == "__main__":
    main()
