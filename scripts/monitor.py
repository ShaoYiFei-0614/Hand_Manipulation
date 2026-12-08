# -*- coding: utf-8 -*-
"""规则驱动的训练监控：读 progress.csv / episodes.jsonl，输出窗口聚合 + A1-A12 命中。

用法：python scripts/monitor.py --run runs/<tag> [--window 10] [--json]
"""
import argparse, json, math, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--window", type=int, default=10)
ap.add_argument("--json", action="store_true")
ap.add_argument("--total-steps", type=int, default=8_000_000)
args = ap.parse_args()

p = os.path.join(args.run, "progress.csv")
if not os.path.exists(p):
    print("NO_PROGRESS %s" % p); sys.exit(2)
rows = []
with open(p, "r", encoding="utf-8") as f:
    import csv
    for r in csv.DictReader(f):
        rows.append(r)
if not rows:
    print("EMPTY %s" % p); sys.exit(2)


def col(k):
    out = []
    for r in rows:
        try:
            out.append(float(r.get(k, "nan")))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return np.array(out)


it = col("iter"); step = col("step"); wall = col("wall")
W = args.window
tail = slice(-W, None)
d = {"iter": int(it[-1]), "step": int(step[-1]), "wall": float(wall[-1]), "n_it": len(rows)}
for k in ["ret", "len", "ever_lift", "hold_end", "max_h", "max_h_max", "n_tip_contact", "grasp_stable",
          "drop", "succ", "kl", "entropy", "value_loss", "policy_loss", "clip_frac",
          "grad_norm", "lr", "r_goal", "r_reach", "r_contact", "r_grip", "r_lift", "r_airborne",
          "r_move", "r_cube_move", "r_hand_pos"]:
    v = col(k)
    if np.all(np.isnan(v)):
        continue
    d[k] = float(np.nanmean(v[tail]))
# sps @10-iter window
n = len(rows)
if n > 1:
    a, b = max(0, n - 11), n - 1
    dt = wall[b] - wall[a]
    d["sps"] = float((step[b] - step[a]) / dt) if dt > 2 else float("nan")

rules = []


def hit(rid, sev, msg, val=None, thr=None):
    rules.append({"rule_id": rid, "severity": sev, "msg": msg, "value": val, "threshold": thr})


# A1 非有限（只看最近 50 行：续训会新增列，老行是空 -> nan，不该算数据坏）
allnan = [k for k in rows[0].keys() if np.any(np.isnan(col(k)[-50:]))]
if allnan:
    hit("A1_nonfinite", "P0", "最近 50 行出现 nan/inf: %s" % allnan[:6])

W_L = min(20, n)
first20 = slice(0, W_L)
kl = col("kl"); el = col("ever_lift"); ret = col("ret"); ent = col("entropy")
vl = col("value_loss"); drop = col("drop"); he = col("hold_end"); rl = col("r_lift")
# A2 kl 尖峰
if np.sum(kl[-2:] > 0.06) == 2:
    hit("A2_kl_spike", "P1", "kl>0.06 连续 2 迭代", float(np.nanmean(kl[-2:])), 0.06)
if np.nanmax(kl[-3:]) > 0.2:
    hit("A2_kl_spike", "P0", "单迭代 kl>0.2", float(np.nanmax(kl[-3:])), 0.2)
# A4 奖励崩塌
if n >= 10:
    prev = float(np.nanmean(ret[-15:-5]))
    cur = float(np.nanmean(ret[-5:]))
    if np.isfinite(prev) and cur < prev - 0.5 * abs(prev):
        hit("A4_reward_collapse", "P1", "ret 5迭代均值比前段低 50%% 以上", cur, prev - 0.5 * abs(prev))
# A4b 能力回退
if np.nanmax(el) >= 0.5 and float(np.nanmean(el[-5:])) < 0.1:
    hit("A4b_capability_loss", "P0", "everLift 从>=0.5 跌到<0.1", float(np.nanmean(el[-5:])), 0.1)
# A5 停增（仅在跑中被外部调用时有意义，用 mtime 粗查）
import time
age = time.time() - os.path.getmtime(p)
d["csv_age_s"] = round(age, 1)
# A6 sps
if "sps" in d and W_L >= 5:
    dt = wall[min(20, n - 1)] - wall[0]
    s0 = (step[min(20, n - 1)] - step[0]) / dt if dt > 0 else float("nan")
    d["sps0"] = float(s0)
    if np.isfinite(s0) and s0 > 0 and d["sps"] < 0.7 * s0:
        hit("A6_sps_drop", "P2", "sps 掉到 <70%% 早期", d["sps"], 0.7 * s0)
# A7 未破土
if step[-1] >= 6e6 and float(np.nanmean(el[-5:])) < 0.01:
    hit("A7_no_breakthrough", "P1", ">=6M 步 everLift 5迭代均值<0.01", float(np.nanmean(el[-5:])), 0.01)
# A8 r_lift 死
if step[-1] >= 2e6 and np.all(np.nan_to_num(rl[-50:]) == 0) and len(rl) >= 50:
    hit("A8_reward_term_dead", "P1", "r_lift 连续 50 迭代=0", 0.0, None)
# A8b r_grip 死（侧向接触是唯一来源，早期为 0 属正常；4M 后仍恒 0 说明侧向始终没出现）
rg_ = col("r_grip")
if (step[-1] >= 4e6 and len(rg_) >= 50 and not np.all(np.isnan(rg_[-50:]))
        and float(np.nanmax(rg_[-50:])) < 1e-3):
    # 阈值 1e-3：实测"死值"是 1.5e-4 量级（grip1b），无列 run 是 NaN（不能当 0 判）
    hit("A8b_grip_dead", "P1", "r_grip 近 50 迭代最大 < 1e-3（>=4M 侧向几乎未出现）",
        float(np.nanmax(rg_[-50:])), 1e-3)
# A9 熵塌
if W_L >= 10 and float(np.nanmean(ent[-1:])) < 0.4 * float(np.nanmean(ent[:10])):
    hit("A9_entropy_collapse", "P2", "entropy < 0.4×前10迭代", float(np.nanmean(ent[-1:])), 0.4 * float(np.nanmean(ent[:10])))
# A10 价值爆炸
med = float(np.nanmedian(vl[first20])) if W_L >= 5 else float("nan")
if W_L >= 5 and np.isfinite(med) and (float(np.nanmean(vl[-3:])) > 100 * med or float(np.nanmean(vl[-3:])) > 1e3):
    hit("A10_value_explode", "P1", "value_loss 爆炸", float(np.nanmean(vl[-3:])), 100 * med)
# A11 会抬不会握
if np.all(el[-10:] >= 0.5) and np.all(drop[-10:] > 0.5) and np.all(he[-10:] < 0.2):
    hit("A11_hold_unstable", "P1", "everLift高但 drop>0.5 且 holdEnd<0.2", float(np.nanmean(he[-10:])), 0.2)
# A12 checkpoint 缺失
have = []
for f in os.listdir(args.run):
    if f.startswith("ckpt_") and f.endswith("k.pt"):
        mt = re.search(r"ckpt_(\d+)k\.pt$", f)
        if mt:
            have.append(int(mt.group(1)) * 1000)
missing = [s for s in range(500000, int(step[-1]) + 1, 500000)
           if not any(s - 100000 < h <= s + 100000 for h in have)]
if missing:
    hit("A12_ckpt_missing", "P0", "缺 checkpoint: %s" % [("ckpt_%dk.pt" % (s // 1000)) for s in missing][:4])

d["rules"] = rules
d["verdict"] = "P0" if any(r["severity"] == "P0" for r in rules) else (
    "P1" if any(r["severity"] == "P1" for r in rules) else "OK")

if args.json:
    print(json.dumps(d, ensure_ascii=False, default=str))
else:
    keys = ["iter", "step", "wall", "sps", "ret", "ever_lift", "hold_end", "max_h",
            "n_tip_contact", "grasp_stable", "drop", "kl", "entropy", "value_loss",
            "policy_loss", "lr", "r_grip", "r_lift", "r_airborne", "r_contact", "csv_age_s"]
    print("== %s  it=%d step=%.3fM wall=%.0fs ==" % (args.run, d["iter"], d["step"] / 1e6, d["wall"]))
    print("  " + "  ".join("%s=%.4g" % (k, d[k]) for k in keys if k in d))
    if rules:
        for r in rules:
            print("  [%s] %s: %s (value=%s thr=%s)" % (r["severity"], r["rule_id"], r["msg"],
                                                       r["value"], r["threshold"]))
    else:
        print("  无规则命中")
    print("  verdict=%s" % d["verdict"])
