# -*- coding: utf-8 -*-
"""手心向上的 6 cm 方块盲旋转任务。

与 cube_spin 共用 WM-Craftnet 口径的奖励和 95 维观测，只改 reset：
  * 模型用 model/scene/arm_hand_palmup.xml（手 mount 绕 world x 翻 180°）；
  * 方块从掌心上方落下，手指先闭到一个固定的 cradle 姿态；
  * 稳定后以实际的掌心持握态作为 p0/R0，再交给 PPO。
"""
import mujoco
import numpy as np

from ..registry import register
from .task import ACT_DIM, N_ARM, N_HAND, CubeSpinTask, quat_mul, quat_to_mat


@register("cube_spin_palmup")
class CubeSpinPalmUpTask(CubeSpinTask):
    name = "cube_spin_palmup"

    def reset(self):
        m, d = self.model, self.data
        self._reset_state()

        # 模型的 home keyframe：26 个 arm/hand 目标；free joint 由 qpos0 补足。
        key = m.key_qpos[0].astype(np.float64).copy()
        d.qpos[:] = key
        d.qvel[:] = 0.0

        pos = np.array(self.reset_cfg.get("cube_pos", [0.56, 0.0, 0.238]), dtype=np.float64)
        noise = np.array(self.reset_cfg.get("cube_pos_noise", [0.0, 0.0, 0.0]), dtype=np.float64)
        if noise.size == 3:
            pos = pos + self.rng.uniform(-1.0, 1.0, 3) * noise
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = pos

        yaw_noise = float(self.reset_cfg.get("yaw_noise_deg", 0.0))
        if yaw_noise > 0.0:
            ang = np.deg2rad(self.rng.uniform(-yaw_noise, yaw_noise))
            qz = np.array([np.cos(ang / 2.0), 0.0, 0.0, np.sin(ang / 2.0)])
            q0 = d.qpos[self.cube_qadr + 3:self.cube_qadr + 7].copy()
            qn = quat_mul(qz, q0)
            d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = qn / np.linalg.norm(qn)

        arm = np.clip(key[:N_ARM], self.cmd_lows[:N_ARM], self.cmd_highs[:N_ARM]).copy()
        hand = np.clip(key[N_ARM:N_ARM + N_HAND], self.cmd_lows[N_ARM:],
                       self.cmd_highs[N_ARM:]).copy()
        flex = np.array([0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16], dtype=np.int64)
        off = float(self.reset_cfg.get("hand_flex_offset", 0.45))
        hand[flex] = np.clip(hand[flex] + off, self.cmd_lows[N_ARM:][flex],
                             self.cmd_highs[N_ARM:][flex])

        self.arm_ref = arm
        self.hand_ref = hand
        self._ema = np.concatenate([arm, hand])
        d.ctrl[self.act_ids] = np.clip(self._ema, self.ctrl_lows, self.ctrl_highs)
        # 与 cube_spin 相同：插值起点锚在指令而不是实测 q，避免第一个 substep 松手。
        self._ctrl_start = self._ema.copy()
        self._ctrl_goal = self._ema.copy()
        self.last_action = np.zeros(ACT_DIM, dtype=np.float64)
        mujoco.mj_forward(m, d)
        self._refresh_contacts()

        for _ in range(int(self.reset_cfg.get("settle_steps", 600))):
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
