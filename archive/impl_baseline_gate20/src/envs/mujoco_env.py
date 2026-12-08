# -*- coding: utf-8 -*-
"""单环境 MuJoCo 封装：frame_skip 线性插值 + 任务委托。"""
import mujoco
import numpy as np

from ..tasks import registry
from ..utils.config import load_yaml


class MujocoEnv:
    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        ecfg = cfg["env"]
        self.model_path = ecfg["model_path"]
        self.frame_skip = int(ecfg.get("frame_skip", 10))
        self.max_episode_steps = int(ecfg.get("max_episode_steps", 250))

        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        if ecfg.get("timestep") is not None:
            self.model.opt.timestep = float(ecfg["timestep"])
        if ecfg.get("integrator"):
            self.model.opt.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + str(ecfg["integrator"]).upper())
        self.data = mujoco.MjData(self.model)

        robot_cfg = load_yaml(ecfg["robot_def"])
        task_cfg = dict(cfg.get("task", {}))
        task_cfg["stages"] = list(cfg.get("stages", []))
        task_cfg["max_episode_steps"] = self.max_episode_steps   # step_coeff 由它归一
        task_cls = registry.get(task_cfg["name"])
        self.task = task_cls(robot_cfg, task_cfg)
        self.task.rng = np.random.RandomState(seed)
        self.task.bind(self.model, self.data)

        self.step_count = 0
        self.episode_return = 0.0
        self._obs = np.zeros(self.task.obs_dim, dtype=np.float64)

    # ------------------------------------------------------------------
    @property
    def obs_dim(self):
        return self.task.obs_dim

    @property
    def act_dim(self):
        return self.task.act_dim

    @property
    def dt(self):
        return self.model.opt.timestep * self.frame_skip

    def set_stage(self, stage):
        self.task.set_stage(stage)

    def reset(self):
        self.step_count = 0
        self.episode_return = 0.0
        self.task.clear_external_stop()
        self._obs = self.task.reset()
        return self._obs.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        # 默认不裁剪：缓冲区里的 logprob 对应原始采样动作，裁剪会让两者不一致（PPO 比率失真）。
        # 目标本身已在 compute_ctrl 里按关节限位 clip，动作尺度只影响增量大小。
        # 需要硬限幅时把 env.clip_action 设为 true，并接受 logprob 与执行动作的偏差。
        if self.cfg.get("env", {}).get("clip_action", False):
            action = np.clip(action, -1.0, 1.0)
        self.task.compute_ctrl(action)
        for k in range(1, self.frame_skip + 1):
            self.data.ctrl[self.task.act_ids] = self.task.ctrl_at(k, self.frame_skip)
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        self.task._refresh_contacts()
        obs = self.task.get_observation()

        done, info = self.task.check_termination()
        truncated = (not done) and self.step_count >= self.max_episode_steps

        # 稠密项在 compute_reward 内 ×step_coeff 并 clip；失败罚与超时结算是"一次性事件"，
        # 不乘 step_coeff、不进 clip（见 task.compute_reward 末尾）。
        reward, terms = self.task.compute_reward(action, self.task.last_action, done, truncated)
        self.episode_return += reward
        self.task.last_action = action.copy()

        info = dict(info)
        info["truncated"] = truncated
        info["reward_terms"] = terms
        info["reward_one_time"] = dict(getattr(self.task, "one_time", {}))
        if getattr(self.task, "_last_fail", None):
            info["failure"] = self.task._last_fail
        info["step"] = self.step_count
        self._obs = obs
        return obs.copy(), float(reward), bool(done), bool(truncated), info

    # ------------------------------------------------------------------
    def render_frame(self, width=640, height=480, camera=None):
        from mujoco import Renderer
        if not hasattr(self, "_renderer"):
            self._renderer = Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self):
        self._renderer = None
