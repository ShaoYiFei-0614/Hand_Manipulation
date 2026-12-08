# -*- coding: utf-8 -*-
"""cube_spin 的实验分支：3.5 cm 方块 + tripod 指尖 reset。

与 cube_spin 的差异只在 reset / 方块几何 / 旋转轴：
  * 方块 half=0.0175 m，质量按同密度缩放；
  * 起始 qpos 来自 .tmp/probe_tripod2.py 的 s=0 快照（拇指/食指/中指围住方块），
    hand_ref = q[6:26] + squeeze_offset，持续施加挤压；
  * spin_axis_mode=object_x 时，旋转轴取 reset 时方块本体系 x 轴
    （即拇指-食指连线方向，coin spin）。
奖励、观测、动作维度完全继承 CubeSpinTask。
"""
import os

import mujoco
import numpy as np

from .task import CubeSpinTask, N_ARM, N_HAND, ACT_DIM, quat_to_mat
from ..registry import register


@register("cube_spin_tripod")
class CubeSpinTripodTask(CubeSpinTask):
    name = "cube_spin_tripod"

    def __init__(self, robot_cfg, task_cfg=None):
        super().__init__(robot_cfg, task_cfg)
        rc = dict(self.cfg.get("reset", {}))
        dp = str(rc.get("tripod_file", "") or "")
        if not dp:
            raise ValueError("[cube_spin_tripod] reset.tripod_file 为空")
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        path = dp if os.path.isabs(dp) else os.path.join(root, dp)
        if not os.path.exists(path):
            raise FileNotFoundError("[cube_spin_tripod] tripod_file 不存在: %s" % path)
        z = np.load(path)
        self._tripod_qpos = np.asarray(z["qpos"], dtype=np.float64).copy()
        if self._tripod_qpos.size != 33:
            raise ValueError("[cube_spin_tripod] qpos 维度 %d != 33" % self._tripod_qpos.size)
        self.cube_half = float(self.cube_cfg.get("half", float(z["half"]) if "half" in z else 0.0175))
        self.cube_half3 = np.full(3, self.cube_half)
        self.cube_mass = float(self.cube_cfg.get("mass", 0.0099248))
        self.spin_axis_mode = str(self.rw.get("spin_axis_mode", "object_x"))
        self._tripod_file = path
        print("[task] cube_spin_tripod reset <- %s (half=%.4f, mass=%.4f, axis=%s)"
              % (path, self.cube_half, self.cube_mass, self.spin_axis_mode), flush=True)

    def bind(self, model, data):
        super().bind(model, data)
        m = self.model
        a = self.cube_half
        for g in self.cube_geoms:
            m.geom_size[g] = [a, a, a]
        m.body_mass[self.cube_body] = self.cube_mass
        I = self.cube_mass * (2.0 * a) ** 2 / 6.0
        m.body_inertia[self.cube_body] = [I, I, I]

    def reset(self):
        m, d = self.model, self.data
        self._reset_state()
        qpos = self._tripod_qpos.copy()
        d.qpos[:] = qpos
        d.qvel[:] = 0.0

        self.arm_ref = np.clip(qpos[:N_ARM], self.cmd_lows[:N_ARM], self.cmd_highs[:N_ARM]).copy()
        self.hand_ref = np.clip(qpos[N_ARM:N_ARM + N_HAND], self.cmd_lows[N_ARM:],
                                self.cmd_highs[N_ARM:]).copy()
        flex = np.array([0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16], dtype=np.int64)
        self.hand_ref[flex] = np.clip(self.hand_ref[flex] + self.squeeze_offset,
                                      self.cmd_lows[N_ARM:][flex], self.cmd_highs[N_ARM:][flex])
        self._ema = np.concatenate([self.arm_ref, self.hand_ref])
        d.ctrl[self.act_ids] = np.clip(self._ema, self.ctrl_lows, self.ctrl_highs)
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
        if self.spin_axis_mode == "object_x":
            axis = self._R0[:, 0]
        elif self.spin_axis_mode == "object_y":
            axis = self._R0[:, 1]
        elif self.spin_axis_mode == "object_z":
            axis = self._R0[:, 2]
        else:
            axis = self.spin_axis
        self.spin_axis = np.asarray(axis, dtype=np.float64)
        self.spin_axis /= max(1e-9, float(np.linalg.norm(self.spin_axis)))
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
