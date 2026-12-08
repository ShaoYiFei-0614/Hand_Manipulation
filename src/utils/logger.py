# -*- coding: utf-8 -*-
"""训练日志：progress.csv + episodes.jsonl + 控制台摘要。"""
import csv
import json
import os
import time

import numpy as np


class TrainLogger:
    def __init__(self, out_dir, run_name="run", extra=None):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.run_name = run_name
        self.t0 = time.time()
        self.progress_path = os.path.join(out_dir, "progress.csv")
        self.ep_path = os.path.join(out_dir, "episodes.jsonl")
        self._csv_fields = self._existing_fields()
        if not os.path.exists(self.ep_path):
            with open(self.ep_path, "w", encoding="utf-8") as f:
                f.write("")
        if extra:
            with open(os.path.join(out_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
                json.dump(extra, f, ensure_ascii=False, indent=1, default=str)

    # ------------------------------------------------------------
    def _existing_fields(self):
        """续训时沿用已有表头，避免把 progress.csv 清空。"""
        if not os.path.exists(self.progress_path) or os.path.getsize(self.progress_path) == 0:
            return None
        try:
            with open(self.progress_path, "r", encoding="utf-8") as f:
                return list(csv.DictReader(f).fieldnames or []) or None
        except Exception:
            return None

    # ------------------------------------------------------------
    def log_episodes(self, episodes):
        if not episodes:
            return
        with open(self.ep_path, "a", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------
    def log_iter(self, it, step, stats, aux=None):
        row = {"iter": it, "step": step, "wall": round(time.time() - self.t0, 1)}
        row.update({k: _f(v) for k, v in (stats or {}).items()})
        row.update({k: _f(v) for k, v in (aux or {}).items()})
        if self._csv_fields is None:
            self._csv_fields = list(row.keys())
            with open(self.progress_path, "w", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=self._csv_fields).writeheader()
        else:
            missing = [k for k in row if k not in self._csv_fields]
            if missing:
                self._csv_fields += missing
                rows = list(csv.DictReader(open(self.progress_path, "r", encoding="utf-8")))
                with open(self.progress_path, "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=self._csv_fields)
                    w.writeheader()
                    for r in rows:
                        w.writerow(r)
        with open(self.progress_path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=self._csv_fields).writerow(row)
        return row

    def summary_line(self, it, step, ep_stats, train_stats):
        parts = ["it %d" % it, "step %.2fM" % (step / 1e6)]
        for k in ("ret", "len", "succ", "ever_lift", "hold_end", "drop", "max_h", "spin_deg", "spin_succ"):
            if k in ep_stats:
                parts.append("%s %.3f" % (k, ep_stats[k]))
        for k in ("entropy", "kl", "value_loss", "policy_loss", "lr"):
            if k in train_stats:
                parts.append("%s %.4g" % (k, train_stats[k]))
        parts.append("elapsed %.1fs" % (time.time() - self.t0))
        return " | ".join(parts)


def _f(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def aggregate_episodes(episodes):
    if not episodes:
        return {}
    keys = ["ep_return", "ep_len", "ever_lift", "hold_h", "max_h", "n_tip_contact", "grasp_stable",
            "spin_deg", "max_spin_deg", "spin_rate", "contact_max", "ncon_cube", "tip_force_max", "no_spin"]
    out = {"n_ep": len(episodes)}
    out["ret"] = float(np.mean([e.get("ep_return", 0.0) for e in episodes]))
    out["len"] = float(np.mean([e.get("ep_len", 0) for e in episodes]))
    for k in keys[2:]:
        vals = [e.get(k, 0.0) for e in episodes if k in e]
        if vals:
            out[k if k != "hold_h" else "hold_end"] = float(np.mean(vals))
    out["ever_lift"] = float(np.mean([e.get("ever_lift", 0.0) for e in episodes]))
    # 真正的"回合最大抬升"取最大，不是均值（均值会掩盖单个成功回合）
    out["max_h_max"] = float(np.max([e.get("max_h", 0.0) for e in episodes]))
    out["succ"] = float(np.mean([float(e.get("max_h", 0.0) > 0.02) for e in episodes]))
    out["drop"] = float(np.mean([float(e.get("failure", "") in ("cube_dropped", "cube_slip")) for e in episodes]))
    out["spin_succ"] = float(np.mean([float(e.get("spin_deg", 0.0) > 90.0) for e in episodes]))
    out["max_spin_deg_max"] = float(np.max([e.get("max_spin_deg", 0.0) for e in episodes]))
    # 起始态分桶：只有"从桌面起步"（demo_ground）的回合才能证明策略自己会抓；
    # 示范帧开局可能手里已经握着方块，混在一起会把 succ/hold_end 抬高。
    g = [e for e in episodes if float(e.get("demo_ground", 1.0)) > 0.5]
    out["n_ep_g"] = len(g)
    out["ever_lift_g"] = float(np.mean([e.get("ever_lift", 0.0) for e in g])) if g else 0.0
    out["succ_g"] = float(np.mean([float(e.get("max_h", 0.0) > 0.02) for e in g])) if g else 0.0
    out["max_h_max_g"] = float(np.max([e.get("max_h", 0.0) for e in g])) if g else 0.0
    out["hold_end_g"] = float(np.mean([e.get("hold_h", 0.0) for e in g])) if g else 0.0
    # 穿透深度：判据要防"用手指戳穿方块换抬升"
    out["pen_max"] = float(np.mean([e.get("pen_max", 0.0) for e in episodes]))
    out["pen_max_max"] = float(np.max([e.get("pen_max", 0.0) for e in episodes]))
    return out
