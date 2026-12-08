# 基线快照：r_lift 门 = 2.0（gate20）

- 备份时间：2026-12-05 01:00（Asia/Hong_Kong）
- 备份原因：第一批优化（`r_lift_gate` 2.0 → 1.5）落码前的完整实现快照，用于回滚与 A/B 对照。
- 备份范围：`src/`、`configs/`、`scripts/`、`tests/`、`doc/`、`model/`、`train.md`、`experience.md`、`README.md`。
  `model/` 含 `scene/arm_hand.xml`（由 `scripts/build_model.py` 生成）；`runs/`、`archive/`、`.tmp/` 不在快照内。

## 基线实验（对照锚点）

`runs/cube_grasp_z1_hand2/rw20m_h2`：20,004,864 步 / 1221 迭代 / 3961 s，冷启动，`final.pt`。

| 指标（末 200 迭代） | 值 |
|---|---|
| ret | +37.95 |
| n_tip | 2.87 |
| r_contact（已乘 coeff） | 0.742 |
| r_lift（已乘 coeff） | −0.285（恒定，门 2.0 从未打开） |
| max_h | 6.0e−06 m |
| ever_lift | 0 |
| 确定性 eval ret | +62.32 |

## 恢复方法

```bash
cd "D:/项目/RobortHand/grasp_v2"
cp -r archive/impl_baseline_gate20/src archive/impl_baseline_gate20/configs \
      archive/impl_baseline_gate20/scripts archive/impl_baseline_gate20/tests \
      archive/impl_baseline_gate20/doc archive/impl_baseline_gate20/model .
cp archive/impl_baseline_gate20/{train.md,experience.md,README.md} .
```

恢复后跑 `python tests/contract_check.py`（应 14/14）+ `python tests/gate_extra.py` 确认回到 gate20 行为。
