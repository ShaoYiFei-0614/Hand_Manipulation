# archive/demo_bc —— 示范 / BC / DAgger 实验链（已从主干移除）

2026-12-03 从主代码中剥离：主干的 `src/`、`configs/cube_grasp.yaml` 不再包含任何示范回放、BC 正则、
示范起始态代码。这里保留完整实现、示范数据与配置，随时可以装回去继续做。

## 目录

| 路径 | 内容 |
|---|---|
| `scripts/demo_env.py` | 闭环专家控制器（hover → descend → 逐步闭合 → 每步抬 1 mm），全部经 `env.step`，用于生成"管线内"示范 |
| `scripts/demo_collect2.py` | 用上面的控制器批量采样，输出 npz（键：obs/act/tag/qpos/qvel/ema/lasta），21/24 成功、4578 帧、最高 11.4 cm |
| `scripts/bc_collect.py` | 早期"直写 `d.ctrl`"的采样器（保留作对照：这种示范经 `env.step` 回放抬升为 0） |
| `scripts/bc_train.py` | 只训 actor 的行为克隆（Adam 3e-4，输出可被 `ppo.init_from` 加载的 ckpt） |
| `scripts/bc_replay.py` | 示范回放 / 质量缩放验证 |
| `scripts/bc_warmstart.py` | 用 BC 权重初始化 actor 的早期脚本 |
| `scripts/dagger.py` | DAgger：策略在环、专家逐帧重标注、聚合重训（3 轮） |
| `configs/*.yaml` | pipe50 / demo_init / demo50 / finetune50 / ft50b 五个实验档 |
| `data/*.npz` | 三批示范数据（10 g 直写、50 g 直写、50 g 管线内含保持帧） |

## 实验结果（详见 ../../train.md §9）

- 直写 ctrl 的示范能抬 4.6–5.1 cm，但反解成动作、经 `env.step` 回放后**抬升归零**：管线每步只允许
  手指目标移动 0.025–0.05 rad，1 rad 的楔入动作要 20–40 步，期间手指把方块推走。
- 把 `task.action.hand_scale` 设为 0.15（现在放在 `configs/opt_hand.yaml`）后，管线内示范可抬 11.4 cm。
- 纯 BC（mse 9.5e-4）闭环 16 回合只有 2 次抬起（7.3 / 4.3 cm），1 s 内脱手。
- BC 初始化 + 3M PPO 精调（bc 系数 0.5）会退回"贴住不抬"（max_h 6.8 mm）。
- DAgger 聚合后 bc_mse 0.002–0.003，闭环仍为 0。

结论：BC 能复现"瞬时抬起"，但不能保持；PPO 的探索会把抓握抖散。这条路线需要"保持"型奖励或更强的
策略表达，单靠示范+BC 过不去。

## 恢复方法

见 `RESTORE.md`：把四个文件里的钩子加回去（已给出原始代码块），再把 `scripts/` `configs/` 移回原位。
