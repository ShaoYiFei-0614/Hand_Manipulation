# -*- coding: utf-8 -*-
"""任务注册表：tasks.<name> 通过这里被 train 入口按配置取用。"""

TASKS = {}


def register(name):
    def _wrap(cls):
        TASKS[name] = cls
        return cls
    return _wrap


def get(name):
    if name not in TASKS:
        # 任务模块按需 import 以完成注册（src.tasks.<name>）
        try:
            import importlib
            importlib.import_module("." + name, package=__package__)
        except ImportError:
            pass
    if name not in TASKS:
        raise KeyError("未知任务 %r，已注册: %s" % (name, sorted(TASKS)))
    return TASKS[name]
