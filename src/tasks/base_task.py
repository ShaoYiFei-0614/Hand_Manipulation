# -*- coding: utf-8 -*-
"""任务基类：机器人索引 + 观测/动作/奖励/终止/重置/姿态预设。"""
from abc import ABC, abstractmethod

import numpy as np


class BaseTask(ABC):
    name = "base"
    reward_names = []

    def __init__(self, robot_cfg: dict, task_cfg: dict = None):
        self.robot_cfg = dict(robot_cfg or {})
        self.cfg = dict(task_cfg or {})

        self.model = None
        self.data = None
        self.rng = None
        self.stage = 1
        self.step_count = 0

        self.command = None
        self.pose_presets = {}
        self.default_pose = None
        self._external_stop = False

        self.joint_names = []
        self.actuator_names = []
        self.qpos_adr = None
        self.qvel_adr = None
        self.joint_lows = None
        self.joint_highs = None
        self.ctrl_lows = None
        self.ctrl_highs = None
        self.act_ids = None
        self._site_ids = {}
        self._body_ids = {}
        self._sensor_names = {}

    # ==================== 绑定 ====================
    def bind(self, model, data):
        self.model, self.data = model, data
        self._setup_robot_indices()
        self._build_pose_presets()

    def _setup_robot_indices(self):
        rc = self.robot_cfg
        m = self.model

        self.joint_names = list(rc["joints"])
        self.actuator_names = list(rc["actuators"])
        assert len(self.joint_names) == len(self.actuator_names), "joints 与 actuators 长度必须一致"

        self.qpos_adr = np.array([m.joint(n).qposadr[0] for n in self.joint_names], dtype=np.int32)
        self.qvel_adr = np.array([m.joint(n).dofadr[0] for n in self.joint_names], dtype=np.int32)
        self.joint_lows = np.array([m.joint(n).range[0] for n in self.joint_names], dtype=np.float64)
        self.joint_highs = np.array([m.joint(n).range[1] for n in self.joint_names], dtype=np.float64)

        self.act_ids = np.array([m.actuator(n).id for n in self.actuator_names], dtype=np.int32)
        self.ctrl_lows = np.array([m.actuator(n).ctrlrange[0] for n in self.actuator_names], dtype=np.float64)
        self.ctrl_highs = np.array([m.actuator(n).ctrlrange[1] for n in self.actuator_names], dtype=np.float64)
        # 动作作用在关节上，安全边界取 joint range 与 ctrlrange 的交集
        self.cmd_lows = np.maximum(self.joint_lows, self.ctrl_lows)
        self.cmd_highs = np.minimum(self.joint_highs, self.ctrl_highs)

        # 只把 list/tuple 形式的条目当索引组（dict 形式留给子类自己解析）
        self._site_ids = {}
        for k, v in self.robot_cfg.get("sites", {}).items():
            if isinstance(v, (list, tuple)):
                self._site_ids[k] = np.array([m.site(s).id for s in v], dtype=np.int32)
        self._body_ids = {}
        for k, v in self.robot_cfg.get("bodies", {}).items():
            if isinstance(v, (list, tuple)):
                self._body_ids[k] = np.array([m.body(b).id for b in v], dtype=np.int32)
        self._sensor_names = self.robot_cfg.get("sensors", {})

    # ==================== 机器人访问接口 ====================
    @property
    def n_joints(self):
        return len(self.joint_names)

    def joint_index(self, name):
        return self.joint_names.index(name)

    def joint_pos(self):
        return self.data.qpos[self.qpos_adr].copy()

    def joint_vel(self):
        return self.data.qvel[self.qvel_adr].copy()

    def joint_limits(self):
        return self.joint_lows.copy(), self.joint_highs.copy()

    def set_ctrl(self, targets):
        self.data.ctrl[self.act_ids] = targets

    def site_positions(self, key):
        ids = self._site_ids[key]
        return np.concatenate([self.data.site_xpos[i].copy() for i in ids])

    def site_positions_matrix(self, key):
        ids = self._site_ids[key]
        return np.stack([self.data.site_xpos[i].copy() for i in ids], axis=0)

    def body_pos(self, key, idx=0):
        return self.data.xpos[self._body_ids[key][idx]].copy()

    def body_pose(self, key, idx=0):
        bid = self._body_ids[key][idx]
        return self.data.xpos[bid].copy(), self.data.xquat[bid].copy()

    def sensor_value(self, name):
        sid = self.model.sensor(name).id
        adr = self.model.sensor_adr[sid]
        dim = self.model.sensor_dim[sid]
        return self.data.sensordata[adr:adr + dim].copy()

    def sensor_norm(self, name):
        return float(np.linalg.norm(self.sensor_value(name)))

    # ==================== 抽象接口 ====================
    @abstractmethod
    def reset(self): ...

    @property
    @abstractmethod
    def obs_dim(self) -> int: ...

    @property
    @abstractmethod
    def act_dim(self) -> int: ...

    @abstractmethod
    def compute_ctrl(self, action) -> np.ndarray: ...

    @abstractmethod
    def get_observation(self) -> np.ndarray: ...

    @abstractmethod
    def compute_reward(self, action, prev_action, done): ...

    # ==================== 终止 ====================
    def check_termination(self):
        if self._external_stop:
            return True, {"failure": "external_stop"}
        return False, {}

    # ==================== 外部指令 ====================
    def set_command(self, command: dict):
        self.command = dict(command or {})
        self._on_command(self.command)

    def _on_command(self, command: dict):
        pass

    def request_stop(self):
        self._external_stop = True

    def clear_external_stop(self):
        self._external_stop = False

    # ==================== 姿态预设 ====================
    def register_pose(self, name, pose: dict):
        self.pose_presets[name] = dict(pose)

    def pose_qpos(self, name):
        """把姿态字典转成 26 维关节角向量（缺省用 home）。"""
        if name not in self.pose_presets:
            raise KeyError("[%s] 未注册姿态: %s" % (self.name, name))
        pose = self.pose_presets[name]
        return np.array([float(pose.get(j, 0.0)) for j in self.joint_names], dtype=np.float64)

    def apply_pose_preset(self, name):
        q = self.pose_qpos(name)
        self.data.qpos[self.qpos_adr] = q
        self.data.ctrl[self.act_ids] = np.clip(q, self.ctrl_lows, self.ctrl_highs)

    def _build_pose_presets(self):
        for name, pose in self.cfg.get("poses", {}).items():
            self.register_pose(name, pose)
        self.default_pose = self.cfg.get("default_pose")

    # ==================== 课程学习 ====================
    def set_stage(self, stage: int):
        self.stage = int(stage)
        self._on_stage_change(self.stage)

    def _on_stage_change(self, stage: int):
        pass
