# 归档：旧奖励 schema 的 overlay 配置

这些 overlay 是**重写奖励之前**的实验档，覆盖的是旧嵌套键（`reward.goal.w`、`reward.airborne.w`、
`reward.lift.h0`、`reward.contact.w` 等）。当前 `src/tasks/cube_grasp/task.py` 用**系数数组**
（`task.reward.r_*_coeff`，长度 = 阶段数），旧键不再被读取，若继续留在 `configs/` 会静默失效。

保留它们只是为了对照 [train.md](../../train.md) 里的历史实验：

| 文件 | 当时的用途 |
|---|---|
| `opt_b.yaml` | arm B 优化档：lift.h0 0.003、contact.w 1.5、σ 0.20、entropy 0.001 |
| `opt_c.yaml` | lift.h0 回到 0.01 的对照 |
| `ref_run4.yaml` | 按参考奖励系数表手写的第一版覆盖（含 max_height / cube_ofr 两项额外奖励） |
| `ref_run5.yaml` | ref_run4 的修正版（z_dead=0） |
| `spec_goal.yaml` | 把 r_goal 写成"三项惩罚相加"的变体 |
| `stage_v1.yaml` | 三档课程 airborne 5.0→2.0→1.0 |
| `stage_mass.yaml` | 方块质量课程（5/12.5/25/50 g） |
| `fix2.yaml` | fix2_8m 的组合档 |

现行可用的实验开关只有 `configs/opt_airborne.yaml` 与 `configs/opt_hand.yaml`。
