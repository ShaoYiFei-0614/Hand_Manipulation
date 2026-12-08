# -*- coding: utf-8 -*-
"""Z1 + 悟机手 右手：在手指间盲旋转 6 cm 方块（无摄像机、actor 不看方块位姿）。

对标 WM-Craftnet 的 in-hand cube rotation（envs/wm_rotation.py +
spin_reward_utils.py），但把"相机 + 特权物体位姿"换成"本体感觉 + 指尖触觉"：
    actor 只看到关节角/关节速度/上一步动作/5 指接触标志/5 指接触力，
    critic 额外看到方块位姿与速度（非对称 PPO）。
动作 20 维 = 手 20 关节的绝对目标偏移；手臂 6 关节冻结在示范帧（armDofNum=0）。

观测（95 维）：
    0:26    关节角（臂 6 + 手 20）
    26:52   关节速度
    52:72   上一步动作（20 维手）
    72:77   5 指接触标志（指尖/远节/中节任一）
    77:82   5 指接触力 / 5 N，clip 到 [0,1]
    82:95   特权：方块位置 3 + 四元数 4 + 线速度 3 + 角速度 3   <- actor 看不到
actor 观测 = 去掉 [82:95] -> 82 维。

奖励（每控制步，参考 WM-Craftnet compute_hand_reward_finger）：
    spin        1.0 * clip(delta_yaw * 20, -6.28, 2.0)
    axis_dev   -0.001 * offaxis^2
    vel        -0.1 * ||cube_linvel||
    contact     0.0 * clip(sum(contact), 0, 5)
    dist       -0.1 * mean(clip((max(||tip-cube||-deadzone,0)/width)^2, 0, 1))
    torque     -0.003 * sum(tau^2)
    work       -0.003 * sum(|tau| * |qd|)
    action     -0.002 * sum(a^2)
    control    -1.0 * ||ctrl_hand - q_hand||
    hand_pose   1.5 * exp(-sum(w*(q_hand - q_ref)^2))
    obj_pos    -100 * ||cube_pos - cube_pos0||^2
    finger_force -0.9 * (exp(0.01*mean(relu(force-2N))) - 1)
一次性（不乘 step_coeff、不进 clip）：
    cube_slip -50 / cube_tilt -50 / no_spin -50
终止：方块位移 > 6 cm 或最低角点贴地；初始 z 轴倾角 > 0.4*pi；
      绕轴角速度 < 0.5 rad/s 连续 60 步。
"""
import os

import mujoco
import numpy as np

from ..base_task import BaseTask
from ..registry import register

OBS_DIM = 95
PRIV_START = 82
PRIV_END = 95
ACT_DIM = 20
N_ARM = 6
N_HAND = 20
SPIN_SCALE = 20.0
HAND_FORCE_SCALE = 5.0


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def mat_to_quat(m):
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def spin_delta(prev_R, curr_R, axis):
    """与 WM-Craftnet spin_reward_utils 同口径：相对旋转 -> 轴角 -> 投影到轴。

    返回 (沿轴增量 * 20, 离轴增量 * 20)，单位 rad（乘 20 后无量纲）。
    """
    rel = np.asarray(curr_R) @ np.asarray(prev_R).T
    q = mat_to_quat(rel)
    if q[0] < 0.0:
        q = -q
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        aa = np.zeros(3)
    else:
        ang = 2.0 * float(np.arctan2(s, q[0]))
        aa = v * (ang / s)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    along = float(np.dot(aa, axis))
    off = float(np.linalg.norm(aa - along * axis))
    return along * SPIN_SCALE, off * SPIN_SCALE


@register("cube_spin")
class CubeSpinTask(BaseTask):
    name = "cube_spin"
    reward_names = ["spin", "axis_dev", "vel", "contact", "dist", "torque", "work",
                    "action", "control", "hand_pose", "obj_pos", "finger_force", "palm"]

    def __init__(self, robot_cfg, task_cfg=None):
        super().__init__(robot_cfg, task_cfg)
        cfg = self.cfg
        self.cube_cfg = dict(cfg.get("cube", {}))
        self.act_cfg = dict(cfg.get("action", {}))
        self.reset_cfg = dict(cfg.get("reset", {}))
        self.term_cfg = dict(cfg.get("termination", {}))
        self.rw = dict(cfg.get("reward", {}))
        self.stage_defs = list(cfg.get("stages", []))
        self.max_episode_steps = int(cfg.get("max_episode_steps", 500))
        self.reward_clip = float(self.rw.get("clip", 20.0))

        # ---- WM-Craftnet rotation.yaml 的系数（未写时取这里的默认值）----
        self.spin_coef = float(self.rw.get("spin_coef", 1.0))
        self.spin_max_rate = float(self.rw.get("spin_max_rate", 2.0))
        self.spin_min_contacts = int(self.rw.get("spin_min_contacts", 2))
        self.vel_coef = float(self.rw.get("vel_coef", -0.1))
        self.contact_coef = float(self.rw.get("contact_coef", 0.0))
        self.finger_coef = float(self.rw.get("finger_coef", 0.1))
        self.distance_deadzone = float(self.rw.get("distance_deadzone", 0.05))
        self.distance_width = float(self.rw.get("distance_width", 0.04))
        self.torque_coef = float(self.rw.get("torque_coef", -0.003))
        self.work_coef = float(self.rw.get("work_coef", -0.003))
        self.action_coef = float(self.rw.get("action_coef", -0.002))
        self.control_coef = float(self.rw.get("control_coef", -0.2))
        self.hand_pose_coef = float(self.rw.get("hand_pose_coef", 0.5))
        self.obj_pos_coef = float(self.rw.get("obj_pos_coef", 100.0))
        self.axis_dev_coef = float(self.rw.get("axis_dev_coef", 0.001))
        self.finger_force_coef = float(self.rw.get("finger_force_coef", 0.9))
        self.finger_force_thresh = float(self.rw.get("finger_force_thresh", 2.0))
        self.finger_force_alpha = float(self.rw.get("finger_force_alpha", 0.01))
        self.palm_contact_coef = float(self.rw.get("palm_contact_coef", 0.0))
        self.spin_axis = np.array(self.rw.get("spin_axis", [0.0, 0.0, 1.0]), dtype=np.float64)
        self.spin_axis /= max(1e-9, float(np.linalg.norm(self.spin_axis)))

        # ---- 动作 ----
        self.hand_abs_scale = float(self.act_cfg.get("hand_abs_scale", 0.4))
        self.ema_alpha = float(self.act_cfg.get("ema_alpha", 0.5))
        self.squeeze_offset = float(self.reset_cfg.get("squeeze_offset", 0.1))
        self.frame_skip = int(self.act_cfg.get("frame_skip", 10))

        # ---- 方块几何 ----
        self.cube_half = float(self.cube_cfg.get("half", 0.03))
        self.cube_body_name = str(self.cube_cfg.get("body", "cube"))
        self.cube_joint_name = str(self.cube_cfg.get("joint", "cube_free"))
        self.cube_half3 = np.full(3, self.cube_half)

        # ---- 终止阈值 ----
        self.fall_dist = float(self.term_cfg.get("fall_dist", 0.06))
        self.fall_penalty = float(self.term_cfg.get("fall_penalty", -50.0))
        self.tilt_penalty = float(self.term_cfg.get("tilt_penalty", -50.0))
        self.tilt_max = float(self.term_cfg.get("tilt_max_frac_pi", 0.4)) * np.pi
        self.no_spin_thresh = float(self.term_cfg.get("no_spin_thresh", 0.5))
        self.no_spin_steps = int(self.term_cfg.get("no_spin_steps", 60))
        self.no_spin_penalty = float(self.term_cfg.get("no_spin_penalty", -50.0))
        self.ground_z = float(self.term_cfg.get("ground_z", 0.005))

        # ---- 示范起始态 ----
        self._demo = None
        self._frames = []
        dp = str(self.reset_cfg.get("demo_frames", "") or "")
        if dp:
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))))
            path = dp if os.path.isabs(dp) else os.path.join(root, dp)
            if os.path.exists(path):
                z = np.load(path)
                self._demo = {k: z[k] for k in ("qpos", "qvel", "ema", "lasta")}
                n = len(self._demo["qpos"])
                self._frames = [int(v) for v in self.reset_cfg.get("frames", []) if 0 <= int(v) < n]
                if not self._frames:
                    raise ValueError("[cube_spin] reset.frames 为空或越界（demo 共 %d 帧）" % n)
                print("[task] cube_spin 起始态 %d 帧 <- %s" % (len(self._frames), path), flush=True)
            else:
                raise FileNotFoundError("[cube_spin] demo_frames 不存在: %s" % path)

        self._ema = None
        self._ctrl_start = None
        self._ctrl_goal = None
        self.hand_ref = None
        self.arm_ref = None
        self._pose_ref = np.zeros(N_HAND)
        self._last_fail = None
        self._spin_ready = False
        self._prev_R = None
        self._p0 = np.zeros(3)
        self._R0 = np.eye(3)
        self._cum_yaw = 0.0
        self._max_yaw = 0.0
        self._disp = 0.0
        self._tilt = 0.0
        self._corner_z = 0.0
        self._ang_z = 0.0
        self._spin_rate = 0.0
        self._step_spin = 0.0
        self._step_off = 0.0
        self._no_spin_counter = 0
        self._contact_max = 0.0
        self._tip_force_max = 0.0
        self.contact_any = np.zeros(5)
        self.contact_tip = np.zeros(5)
        self.contact_distal = np.zeros(5)
        self.contact_mid = np.zeros(5)
        self.finger_force = np.zeros(5)
        self.reward_terms = {}
        self.one_time = {}
        self._ncon_cube = 0
        self._palm_contact = 0

    # ---------------------------------------------------------------- 绑定
    def bind(self, model, data):
        super().bind(model, data)
        m = self.model
        self.cube_body = m.body(self.cube_body_name).id
        self.cube_jnt = m.joint(self.cube_joint_name)
        self.cube_qadr = int(self.cube_jnt.qposadr[0])
        self.cube_vadr = int(self.cube_jnt.dofadr[0])
        self.cube_geoms = np.array([g for g in range(m.ngeom)
                                    if m.geom_bodyid[g] == self.cube_body], dtype=np.int32)

        self.finger_names = ["thumb", "index", "middle", "ring", "pinky"]
        self._contact_map = -np.ones((m.nbody, 2), dtype=np.int32)
        for fi, fname in enumerate(self.finger_names):
            for pi, bname in enumerate(self.robot_cfg["bodies"]["fingers"][fname]):
                self._contact_map[m.body(bname).id] = (fi, pi)
        self._palm_ids = np.array([m.body(b).id for b in
                                   [n for n in ("r_mount", "link06", "r_wrist")
                                    if n in [m.body(i).name for i in range(m.nbody)]]], dtype=np.int32)
        self._home = np.zeros(len(self.joint_names))

    def _p(self, key, default):
        return float(self.rw.get(key, default))

    # ---------------------------------------------------------------- 维度
    @property
    def obs_dim(self):
        return OBS_DIM

    @property
    def act_dim(self):
        return ACT_DIM

    # ---------------------------------------------------------------- 几何
    def cube_pos(self):
        return self.data.xpos[self.cube_body].copy()

    def cube_quat(self):
        return self.data.xquat[self.cube_body].copy()

    def cube_vel(self):
        v = self.data.qvel[self.cube_vadr:self.cube_vadr + 6].copy()
        return v[:3], v[3:]

    def cube_min_corner_z(self):
        R = quat_to_mat(self.cube_quat())
        h = self.cube_half3
        sup = float(h[0] * abs(R[2, 0]) + h[1] * abs(R[2, 1]) + h[2] * abs(R[2, 2]))
        return float(self.cube_pos()[2] - sup)

    # ---------------------------------------------------------------- 接触/自旋状态
    def _refresh_contacts(self):
        d = self.data
        self._palm_contact = 0
        self.contact_tip[:] = 0.0
        self.contact_distal[:] = 0.0
        self.contact_mid[:] = 0.0
        self.finger_force[:] = 0.0
        n = 0
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self.cube_geoms:
                other = g2
            elif g2 in self.cube_geoms:
                other = g1
            else:
                continue
            n += 1
            bid = int(self.model.geom_bodyid[other])
            if bid in self._palm_ids:
                self._palm_contact += 1
            fi, pi = self._contact_map[bid]
            if fi < 0:
                continue
            if pi == 0:
                self.contact_tip[fi] = 1.0
            elif pi == 1:
                self.contact_distal[fi] = 1.0
            else:
                self.contact_mid[fi] = 1.0
            res = np.zeros(6)
            mujoco.mj_contactForce(self.model, d, i, res)
            self.finger_force[fi] += float(np.linalg.norm(res[:3]))
        self._ncon_cube = n
        self.contact_any = np.maximum(np.maximum(self.contact_tip, self.contact_distal), self.contact_mid)
        self._contact_max = max(self._contact_max, float(self.contact_any.sum()))
        self._tip_force_max = max(self._tip_force_max, float(self.finger_force.max()))
        self._update_spin_state()

    def _update_spin_state(self):
        if not self._spin_ready:
            return
        R = quat_to_mat(self.cube_quat())
        self._step_spin, self._step_off = spin_delta(self._prev_R, R, self.spin_axis)
        self._prev_R = R
        self._cum_yaw += self._step_spin / SPIN_SCALE
        self._max_yaw = max(self._max_yaw, abs(self._cum_yaw))
        vlin, vang = self.cube_vel()
        self._ang_z = abs(float(np.dot(vang, self.spin_axis)))
        self._spin_rate = float(np.linalg.norm(vang))
        if self._ang_z < self.no_spin_thresh:
            self._no_spin_counter += 1
        else:
            self._no_spin_counter = 0
        self._disp = float(np.linalg.norm(self.cube_pos() - self._p0))
        self._corner_z = self.cube_min_corner_z()
        axis_body = self._R0.T @ self.spin_axis
        cur = R @ axis_body
        self._tilt = float(np.arccos(np.clip(float(np.dot(cur, self.spin_axis)), -1.0, 1.0)))

    # ---------------------------------------------------------------- 动作 -> ctrl
    def compute_ctrl(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size != ACT_DIM:
            raise ValueError("[cube_spin] 动作维度 %d != %d" % (a.size, ACT_DIM))
        if self.hand_ref is None:
            raise RuntimeError("[cube_spin] 需要先 reset() 建立 hand_ref")
        target = np.empty(len(self.joint_names), dtype=np.float64)
        target[:N_ARM] = self.arm_ref
        target[N_ARM:] = self.hand_ref + self.hand_abs_scale * np.clip(a, -1.0, 1.0)
        target = np.clip(target, self.cmd_lows, self.cmd_highs)
        if self._ema is None:
            self._ema = target.copy()
        else:
            self._ema = self.ema_alpha * target + (1.0 - self.ema_alpha) * self._ema
        self._ema = np.clip(self._ema, self.cmd_lows, self.cmd_highs)
        prev = self._ctrl_goal if self._ctrl_goal is not None else self._ema
        self._ctrl_start = prev.copy()
        self._ctrl_goal = self._ema.copy()
        return self._ctrl_goal

    @property
    def ctrl_goal(self):
        return self._ctrl_goal

    def ctrl_at(self, k, n):
        a = float(k) / float(n)
        return self._ctrl_start + (self._ctrl_goal - self._ctrl_start) * a

    # ---------------------------------------------------------------- 观测
    def get_observation(self):
        q = self.joint_pos()
        qd = self.joint_vel()
        c = self.cube_pos()
        cq = self.cube_quat()
        vl, va = self.cube_vel()
        obs = np.empty(OBS_DIM, dtype=np.float64)
        obs[0:26] = q
        obs[26:52] = qd
        obs[52:72] = self.last_action[:ACT_DIM]
        obs[72:77] = self.contact_any
        obs[77:82] = np.clip(self.finger_force / HAND_FORCE_SCALE, 0.0, 1.0)
        obs[82:85] = c
        obs[85:89] = cq
        obs[89:92] = vl
        obs[92:95] = va
        return obs

    # ---------------------------------------------------------------- 奖励
    def compute_reward(self, action, prev_action, done=False, truncated=False):
        d = self.data
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return 0.0, {"error": "model NAN", "nan": 1.0}

        a = np.asarray(action, dtype=np.float64).reshape(-1)
        q = self.joint_pos()
        qh = q[N_ARM:]
        c = self.cube_pos()
        cq = self.cube_quat()
        R = quat_to_mat(cq)
        vl, va = self.cube_vel()
        terms = {}

        # 只有方块确实还在手里才给自旋奖励，避免把"把方块甩出去"当成旋转刷分。
        spin_gate = 1.0 if self._ncon_cube >= self.spin_min_contacts else 0.0
        terms["spin"] = self.spin_coef * spin_gate * float(
            np.clip(self._step_spin, -6.28, self.spin_max_rate))
        terms["axis_dev"] = -self.axis_dev_coef * float(self._step_off ** 2)
        terms["vel"] = self.vel_coef * float(np.linalg.norm(vl))
        terms["contact"] = self.contact_coef * float(np.clip(self.contact_any.sum(), 0.0, 5.0))

        tips = self.site_positions_matrix("fingertips")
        dist = np.linalg.norm(tips - c, axis=1)
        excess = np.maximum(dist - self.distance_deadzone, 0.0)
        nd = excess / max(self.distance_width, 1e-9)
        terms["dist"] = -self.finger_coef * float(np.clip(nd * nd, 0.0, 1.0).mean())

        tau = d.actuator_force[self.act_ids[N_ARM:]]
        qd = qd_hand = self.joint_vel()[N_ARM:]
        terms["torque"] = self.torque_coef * float(np.sum(tau * tau))
        terms["work"] = self.work_coef * float(np.sum(np.abs(tau) * np.abs(qd_hand)))
        terms["action"] = self.action_coef * float(np.sum(a * a))
        terms["control"] = self.control_coef * float(np.linalg.norm(self._ctrl_goal[N_ARM:] - qh))

        delta = qh - self._pose_ref
        terms["hand_pose"] = self.hand_pose_coef * float(np.exp(-float(np.sum(delta * delta))))
        terms["obj_pos"] = -self.obj_pos_coef * float(np.sum((c - self._p0) ** 2))

        excess_f = np.maximum(self.finger_force - self.finger_force_thresh, 0.0)
        terms["finger_force"] = -self.finger_force_coef * float(
            np.exp(self.finger_force_alpha * float(np.mean(excess_f))) - 1.0)
        terms["palm"] = -self.palm_contact_coef * float(self._palm_contact)

        reward = float(np.clip(float(sum(terms.values())), -self.reward_clip, self.reward_clip))
        self.one_time = {}
        if done and self._last_fail:
            pen = {"cube_slip": self.fall_penalty, "cube_tilt": self.tilt_penalty,
                   "no_spin": self.no_spin_penalty}.get(self._last_fail, 0.0)
            reward += pen
            self.one_time[self._last_fail] = pen
        self._last_pose = float(terms["hand_pose"])
        self._last_torque = float(np.sum(np.abs(tau)))
        self.reward_terms = terms
        return reward, terms

    # ---------------------------------------------------------------- 终止
    def check_termination(self):
        done, info = super().check_termination()
        if done:
            return True, info
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            return True, {"failure": "model_nan"}
        self._last_fail = None
        if self._disp > self.fall_dist or self._corner_z < self.ground_z:
            self._last_fail = "cube_slip"
            return True, {"failure": "cube_slip"}
        if self._tilt > self.tilt_max:
            self._last_fail = "cube_tilt"
            return True, {"failure": "cube_tilt"}
        if self._no_spin_counter >= self.no_spin_steps:
            self._last_fail = "no_spin"
            return True, {"failure": "no_spin"}
        return False, {}

    def get_metrics(self):
        return {
            "spin_deg": float(self._cum_yaw * 180.0 / np.pi),
            "max_spin_deg": float(self._max_yaw * 180.0 / np.pi),
            "spin_rate": float(self._spin_rate),
            "ever_spin": float(self._max_yaw * 180.0 / np.pi > 90.0),
            "contact_max": float(self._contact_max),
            "ncon_cube": float(self._ncon_cube),
            "tip_force_max": float(self._tip_force_max),
            "no_spin": float(self._no_spin_counter),
            "fell": float(self._disp > self.fall_dist or self._corner_z < self.ground_z),
            "tilted": float(self._tilt > self.tilt_max),
            "hand_pose": float(getattr(self, "_last_pose", 0.0)),
            "torque": float(getattr(self, "_last_torque", 0.0)),
            "cube_z": float(self.cube_pos()[2]),
        }

    # ---------------------------------------------------------------- 重置
    def _reset_state(self):
        self._last_fail = None
        self._last_pose = 0.0
        self._last_torque = 0.0
        self._contact_max = 0.0
        self._tip_force_max = 0.0
        self._no_spin_counter = 0
        self._cum_yaw = 0.0
        self._max_yaw = 0.0
        self._disp = 0.0
        self._tilt = 0.0
        self._corner_z = 0.0
        self._spin_ready = False
        self._prev_R = None
        self._ema = None
        self.reward_terms = {}
        self.one_time = {}

    def reset(self):
        if self._demo is None:
            raise RuntimeError("[cube_spin] 没有 demo 起始态")
        m, d = self.model, self.data
        self._reset_state()
        f = int(self._frames[self.rng.randint(0, len(self._frames))])
        qpos = self._demo["qpos"][f].astype(np.float64).copy()
        d.qpos[:] = qpos
        d.qvel[:] = 0.0

        yaw_noise = float(self.reset_cfg.get("yaw_noise_deg", 0.0))
        if yaw_noise > 0.0:
            ang = np.deg2rad(self.rng.uniform(-yaw_noise, yaw_noise))
            qz = np.array([np.cos(ang / 2.0), 0.0, 0.0, np.sin(ang / 2.0)])
            q0 = d.qpos[self.cube_qadr + 3:self.cube_qadr + 7].copy()
            qn = quat_mul(qz, q0)
            d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = qn / np.linalg.norm(qn)

        self.arm_ref = np.clip(qpos[:N_ARM], self.cmd_lows[:N_ARM], self.cmd_highs[:N_ARM]).copy()
        self.hand_ref = np.clip(self._demo["ema"][f, N_ARM:], self.cmd_lows[N_ARM:],
                                self.cmd_highs[N_ARM:]).copy()
        # 示范帧只是"抓握中途"，ctrl=ema 会让手继续闭合、1-2 s 后把方块挤出去。
        # 给屈曲关节加一个恒定内向偏置，让 PD 在接触后仍保有挤压力（实测 100 s 不滑）。
        flex = np.array([0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16], dtype=np.int64)
        self.hand_ref[flex] = np.clip(self.hand_ref[flex] + self.squeeze_offset,
                                      self.cmd_lows[N_ARM:][flex], self.cmd_highs[N_ARM:][flex])
        self._ema = np.concatenate([self.arm_ref, self.hand_ref])
        d.ctrl[self.act_ids] = np.clip(self._ema, self.ctrl_lows, self.ctrl_highs)
        # 绝对目标动作：插值起点必须锚在上一条指令（不是实测 q），否则每个控制步的
        # 第 1 个 substep 都会把 PD 误差清零、瞬间松开方块（实测 38 步内滑落）。
        self._ctrl_start = self._ema.copy()
        self._ctrl_goal = self._ema.copy()
        self.last_action = np.zeros(ACT_DIM, dtype=np.float64)
        mujoco.mj_forward(m, d)
        self._refresh_contacts()

        for _ in range(int(self.reset_cfg.get("settle_steps", 0))):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self._pose_ref = self.joint_pos()[N_ARM:].copy()
        self._refresh_contacts()

        self._p0 = self.cube_pos()
        self._R0 = quat_to_mat(self.cube_quat())
        self._prev_R = self._R0
        self._cum_yaw = 0.0
        self._max_yaw = 0.0
        self._no_spin_counter = 0
        self._disp = 0.0
        self._corner_z = self.cube_min_corner_z()
        self._tilt = 0.0
        self._step_spin = 0.0
        self._step_off = 0.0
        self._spin_ready = True
        return self.get_observation()
