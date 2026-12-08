# -*- coding: utf-8 -*-
"""M8: 训练曲线斜率报告 —— 对比一段 run 的"前 20 / 中段 / 末 10"迭代均值，判断各项奖励与能力是否在动。
用法: python scripts/slope_report.py runs/cube_grasp_z1_hand2/l5_1m [--first 20] [--last 10]
"""
import argparse, csv, os, sys
import numpy as np

COLS = ['ret','ever_lift','max_h','succ','hold_end','r_contact','r_airborne','r_lift','r_goal',
        'n_tip_contact','value_loss','policy_loss','entropy','kl','sps']

def load(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows

def nums(rows, k):
    out = []
    for r in rows:
        try:
            out.append(float(r[k]))
        except (KeyError, TypeError, ValueError):
            out.append(float('nan'))
    return np.array(out, dtype=np.float64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--first', type=int, default=20)
    ap.add_argument('--last', type=int, default=10)
    a = ap.parse_args()
    p = os.path.join(a.run_dir, 'progress.csv')
    rows = load(p)
    n = len(rows)
    if n == 0:
        print('empty progress.csv'); return 1
    f, l = min(a.first, n), min(a.last, n)
    steps = nums(rows, 'step') if 'step' in rows[0] else np.arange(n)
    print('run: %s   iters=%d   steps=%d..%d   last_sps=%.0f' % (
        a.run_dir, n, int(np.nanmax(steps)), int(steps[-1]),
        np.nanmean(nums(rows[-l:], 'sps')) if 'sps' in rows[0] else -1))
    print('%-14s %10s %10s %10s %10s' % ('metric', 'first%d' % f, 'mid%.0f' % (n/2), 'last%d' % l, 'delta'))
    hdr = None
    for k in COLS:
        if k not in rows[0]:
            continue
        v = nums(rows, k)
        if not np.isfinite(v).any():
            continue
        fv = np.nanmean(v[:f]); mv = np.nanmean(v[n//2-l//2:n//2+l//2+1]); lv = np.nanmean(v[-l:])
        print('%-14s %10.4f %10.4f %10.4f %+10.4f' % (k, fv, mv, lv, lv-fv))
    # 能力门限（描述里的复现目标）
    ever = nums(rows, 'ever_lift') if 'ever_lift' in rows[0] else None
    if ever is not None:
        w = np.nanmean(ever[-l:])
        print('\nGATE  everLift(last%d)=%.3f  (>=0.90 -> REPRODUCED)   max_h(last%d)=%.4f' % (
            l, w, l, np.nanmean(nums(rows[-l:], 'max_h'))))
    return 0

if __name__ == '__main__':
    sys.exit(main())
