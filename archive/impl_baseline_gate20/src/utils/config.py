# -*- coding: utf-8 -*-
"""YAML 配置加载 + 深度合并 + 点号访问。"""
import copy
import os

import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_configs(paths):
    cfg = {}
    for p in paths:
        cfg = deep_merge(cfg, load_yaml(p))
    return cfg


class Cfg(dict):
    """支持 cfg.a.b 访问的字典。"""

    def __getattr__(self, item):
        try:
            v = self[item]
        except KeyError:
            raise AttributeError(item)
        return Cfg(v) if isinstance(v, dict) else v


def save_yaml(cfg, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
