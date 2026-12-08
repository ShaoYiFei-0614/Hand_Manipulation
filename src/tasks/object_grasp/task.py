# -*- coding: utf-8 -*-
"""object_grasp：与 cube_grasp 共用奖励/控制/DR 链路，几何由 task.object 段描述。

新增物体只需：
  1) scripts/build_model.py --object <name> 生成 model/scene/arm_hand_<name>.xml；
  2) configs/object_<name>.yaml 覆盖 env.model_path 与 task.object（geom_type/size/half/z）。
"""
import copy

from ..cube_grasp.task import CubeGraspTask
from ..registry import register


@register("object_grasp")
class ObjectGraspTask(CubeGraspTask):
    name = "object_grasp"

    def __init__(self, robot_cfg, task_cfg=None):
        cfg = dict(task_cfg or {})
        obj = dict(cfg.get("object", {}))
        if obj:
            # 物体段覆盖 cube 段；未写的键（奖励/DR/课程）沿用 cube_grasp 的默认值。
            cube = dict(cfg.get("cube", {}))
            cube.update(obj)
            cfg["cube"] = cube
        # robot 配置里的 bodies.cube 指向 XML 的物体 body 名；非 cube 物体在 scene 里叫 obj，
        # 这里在副本上改指，避免污染共享的 robot_cfg。
        robot_cfg = copy.deepcopy(robot_cfg)
        body_name = obj.get("body", "cube")
        bodies = robot_cfg.get("bodies", {}) or {}
        for key, val in list(bodies.items()):
            if isinstance(val, (list, tuple)):
                bodies[key] = [body_name if b == "cube" else b for b in val]
        super().__init__(robot_cfg, cfg)
