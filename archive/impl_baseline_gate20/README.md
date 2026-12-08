# Z1 + 悟机手 Hand2 方块抓取（PPO 教师策略，纯 CPU）

复现 `描述.txt` 的任务：Unitree Z1 六轴臂 + 悟机手 Hand2 beta2 右手，从桌面上抓起 6cm × 6cm × 6cm 方块，
抬到 8cm 左右并保持。26 自由度（臂 6 + 手 20），单进程 16 个 MuJoCo 环境并行采样，PPO 在 CPU 上训练。

![home 姿态](runs/frames/home_iso.png)

## 目录

```
configs/            cube_grasp.yaml（主配置，所有可调参数）、opt_b.yaml（优化档 overlay）、robot_wuji2.yaml（机器人索引表）
model/scene/        arm_hand.xml（由 scripts/build_model.py 生成，勿手改）
mujoco_menagerie/   unitree_z1 原始模型（上游资产）
wuji-description/   悟机手 Hand2 right.xml（上游资产）
scripts/            build_model.py 拼模型 · record_video.py 出片 · monitor.py 训练监控 · slope_report.py 曲线斜率
                    probe_fk.py / probe_hand.py 建模期 FK 探针 · dump_model.py / test_render.py 调试
archive/demo_bc/    已从主干剥离的示范/BC/DAgger 实验（脚本 + 配置 + 示范数据 + 恢复说明）
src/tasks/          base_task.py（关节/site/body 索引层）· cube_grasp/task.py（122 维观测、26 维动作、8 项奖励、终止）
src/envs/           mujoco_env.py（frame_skip 循环 + ctrl 插值）
src/algorithms/     module.py（ActorCritic）· ppo.py（手写 PPO）· storage.py（GAE）
src/train/          train_ppo.py（入口）· vec_env.py（spawn 子进程向量环境）
src/utils/          config.py（YAML 深合并）· logger.py（progress.csv / episodes.jsonl）
tests/              smoke_env.py(L0) · contract_check.py(L1) · reward_probe.py(L2) · gate_extra.py(M1–M5) · eval_ckpt.py(L4)
```

## 环境

纯 CPU，实测解释器 `D:\conda\envs\robodog\python.exe`（Python 3.10, mujoco 3.17, torch 2.14+cpu）。

```bash
python scripts/build_model.py          # 由上游 MJCF 拼出 model/scene/arm_hand.xml
python tests/smoke_env.py              # L0：维度/步频/观测有限性
python tests/contract_check.py         # L1：14 项接口契约（退出码 0 = 全过）
python tests/reward_probe.py           # L2：8 项奖励逐项手算对齐
python tests/gate_extra.py             # M1–M5：配置生效/actor 112/warmstart/EMA/种子复现
```

## 训练

```bash
python -m src.train.train_ppo --config configs/cube_grasp.yaml --num-envs 16 --total-steps 8000000 --tag repro_8m
# 续训：--resume runs/cube_grasp_z1_hand2/repro_8m/latest.pt --total-steps 8000000
# 优化档（更小的抬升门槛 + 更小的探索噪声）：
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/opt_b.yaml --tag optb_8m
```

产物都在 `runs/<run.name>/<tag>/`：`progress.csv`（每迭代一行，含 8 项奖励分解）、`episodes.jsonl`、
`config_snapshot.json`（合并后的完整配置，单源可回溯）、`ckpt_XXXk.pt` / `latest.pt`。

## 评测与观察

```bash
python tests/eval_ckpt.py --ckpt runs/cube_grasp_z1_hand2/repro_8m/latest.pt --episodes 8   # 确定性策略
python tests/eval_ckpt.py --ckpt ... --stochastic                                           # 采样策略
python scripts/record_video.py --ckpt ... --out runs/videos/x.mp4 --stride 3                 # 出片（25fps）
python scripts/monitor.py --csv runs/cube_grasp_z1_hand2/repro_8m/progress.csv               # A1–A12 规则
python scripts/slope_report.py --csv ...                                                     # first/mid/last 均值
```

## 规格对照（要点）

| 项 | 取值 |
|---|---|
| 观测 actor | 112 = q26 \| q̇26 \| 5 指尖15 \| 方块 pos3 + quat4 \| 上一步动作26 \| 5 指接触5 \| 腕 pos3 + quat4 |
| 观测 critic | 122 = 上面 + 在 74:84 插入 [方块线速度3, 角速度3, 四元数4(去符号)] |
| 动作 | target = q + 0.01·a → clip 关节限位 → EMA(0.5) → frame_skip=10 步内从实测 q 线性插值到目标 |
| 奖励 | goal / reach / contact / lift / airborne / move / cube_move / hand_pos，系数数组（分段数），Σ×step_coeff 后 clip ±20；失败罚/超时结算为一次性项 |
| PPO | γ0.998 λ0.98 clip0.2 target_kl0.02 vclip0.2 ent0.005 vc0.5 grad0.5 epochs5 batch512 lr3e-4→10% |

完整推导、与 `描述.txt` 的逐条差异见 [doc/design.md](doc/design.md)，训练结果见 [train.md](train.md)，
踩坑经验见 [experience.md](experience.md)。

## 训练结果（实验 `cube_grasp_repro_001`）

三条臂，最好一条跑到 8.01M 步：确定性评估回报 **+143.1**（基线 +38.0）、平均指接触 **1.30**（基线 0.37），
策略能下压并包住方块，但 **everLift = 0.000、方块最大抬升 0.7 mm** —— 能力未复现。

| 臂 | 配置差异 | 步数 | 确定性回报 | n_tip 接触 | everLift | max_h |
|---|---|---|---|---|---|---|
| A `repro_8m` | 字面实现（z=指尖，h0=0.01） | 5.00M | +38.0 | 0.23 | 0.000 | 0.3 mm |
| A2 `repro_8m_v2` | z=方块中心，h0=0.005 | 3.36M | — | 0.45 | 0.002 | 0.9 mm |
| B `optb_8m` | h0=0.003, σ0.2, ent0.001, contact×1.5 | 8.01M | **+143.1** | **1.30** | 0.000 | 0.7 mm |


**2026-12-03：按参考实现重写奖励后的 20M 长训练 `rw20m`（仍未抬起）。** 奖励改为参考口径的系数数组
（终值档 r_goal_coeff 0.5 / r_goal_height 6.0 / r_lift 2.0 / r_airborne 2.0 / r_maxHight 3.0 / r_special_height 0.0），
稠密项 ×step_coeff 后 clip ±20，失败罚与超时结算为一次性项、不缩放；home 姿态与 PPO 超参未动。

| 项 | 结果 |
|---|---|
| 步数 / 迭代 / 用时 | 20.0M / 1221 / 3693 s |
| 训练 ret | −2.4（0–1.6M）→ 24.6 → 31.5（11M）→ 30.6（末段），最好 it795 = 34.1 |
| entropy | 10.9 → 25.0 单调升（σ 0.37→0.45） |
| ever_lift | 峰值 0.016（8–10M），末期 0.003 |
| max_h / 单回合最高 | 3.8 mm / 12.4 mm |
| 确定性 eval（final / best） | ret 82.3 / 96.9，max_h 2.3 / 4.6 mm，everLift 0 |

曲线判据：**ret 8M 后横盘、entropy 单向上升、抬升窗口关闭**；录像 `runs/videos/rw20m.mp4`
（抽帧 `runs/frames/rw20/*.png`）显示掌压顶面、四指垂侧包住方块，但方块始终贴地。
完整曲线表、逐项诊断与三条下一轮候选见 [train.md](train.md) 第 11 节。

**2026-12-03：动作/测量管线对齐参考实现后重训的 20M `rw20m_fix`（抖动消失，仍未抬起）。** 7 项对齐（scale 0.05→0.01、
ctrl 起点锚回实测 q、关闭 clip_action、腕速改 `mj_objectVelocity`、contact_any 去中节、reset 全关节 ±0.03 且方块 0.50–0.60、
三指外展角对齐 `INIT_ANGLES`）后，臂力矩纹波从 2.53 降到 0.094 N·m（27×），录像不再抖。

| 项 | 结果 |
|---|---|
| 步数 / 迭代 / 用时 | 20.0M / 1221 / 3805 s |
| 训练 ret | −44.5（0–1.8M）→ 28.0 → 39.3（14M）→ 40.9（末段），最好 it958 = 43.3 |
| entropy | 12.0 → 23.7 单调升 |
| ever_lift | 全程 0 |
| max_h / 单回合最高 | 0.0 mm / 0.2 mm（都在 3M 前） |
| 确定性 eval（final） | ret **+127.8**，max_h 0.0，everLift 0 |
| 接触 | n_tip 0.60 → 2.62（比 rw20m 的 1.4 更饱和） |

判定：管线问题修好了、回报更高、接触更多，但**抬升仍为 0**；手部尺度 0.01 使 1 rad 闭合要 ~200 控制步，
“楔入”窗口消失，策略停在“多指压住方块”的局部最优。录像 `runs/videos/rw20m_fix.mp4`（抽帧 `runs/frames/fix/*.png`），
完整数据见 [train.md](train.md) 第 13 节。
**2026-12-03：保留 contact、翻倍 airborne、手部加速后重训的 20M `rw20m_fix3`（指标全面提升，仍未抬起）。**
`hand_scale` 0.05、`r_contact_coeff` 保持 [1.0, 0.8, 0.5]、`r_airborne_coeff` [2.0, 4.0, 4.0]。

| 项 | fix3 | fix（上一轮） |
|---|---|---|
| 末 200 迭代 ret | **+53.46** | +39.18 |
| n_tip / r_contact | **3.47 / 0.927** | 2.50 / 0.744 |
| r_airborne | **0.0011** | 0.0000 |
| max_h / 单回合最高 | 0.5 mm / 2.0 mm | 0.0 mm / 0.2 mm |
| 确定性 eval（`--stage -1`） | **+72.02**，everLift 0 | — |

接触已经"五指全贴"，`r_lift` 的门早被打开，但策略没有跨到"收紧+上提"。录像 `runs/videos/rw20m_fix3.mp4`
（抽帧 `runs/frames/fix3/*.png`）；诊断与三条下一轮候选见 [train.md](train.md) 第 16 节。
### 候选 1：手部预抓姿态课程 + 起始穿透修复（2026-12-03）

实现探针时发现一个独立 bug：home 的指尖 z=0.046–0.065 与方块顶面 0.06 同层，40 次 reset 有 **8 次**手-方块初始穿透
（最深 1.7 cm），a=0 走 20 步方块被顶开最多 2.5 cm——每回合开头就有 20% 概率是"已经被物理炸开"的起始态。

修法（不改手型）：抬臂**上移到模型层**——home keyframe 与 `home_pose` 的 joint2 由 2.33 改为 2.26
（指尖 z 0.093–0.113 vs 方块顶面 0.06），reset 偏移回归 0；另加 `task.reset.hand_pregrasp = 0.15`
（15 个屈曲手关节 +0.15 rad，从"半闭合"出发）。实测 200 次 reset **最深穿透 0.00000 m、0 次 > 1 mm**，
a=0 漂移 max 2.5 cm→1.04 cm；reset 末尾还有净空保护（穿透 < −1 mm 时 joint2 每次 −0.015 rad，最多 4 次，当前不触发）。
门禁新增 M6/M7；`contract_check` 14/14、`gate_extra` PASS。

修改 1（手部加权探索）：`ppo.hand_std_gain = 2.0`，手 20 维 σ 0.368→0.736（臂 6 维不变），
PPO 超参未动；详见 [train.md](train.md) 第 18 节。

训练：`--tag rw20m_pg`（20M，jobId `bash-29020eb92afb4851`）——**结果：仍未抬起**。末 200 迭代 ret +39.4、
r_contact 0.746、max_h 0.1 mm；确定性 eval `--stage -1` ret +52.59、everLift 0。

但这一轮把一个**测量口径**问题暴露出来：fix3 的 reset 有 20%（8/40）回合手已经嵌进方块 1.7 cm，
开局即 5 指接触、方块还会被弹起，因此 fix3 的 n_tip 3.47 / r_contact 0.927 含有穿透水分；
修掉穿透后接触回落到真实的 0.75。此后所有对比都应以"reset 零穿透"为准。细节见 [train.md](train.md) 第 17 节。


早期诊断（脚本 oracle 12 组闭环抓取全部失败）：手横向跨度 0.116 m、方块 0.06 m，五指包握不可能，
2–3 指捏取的摩擦不足以抬起 50 g 方块。完整数据、录像评审与下一步方案见 [train.md](train.md)。
录像：`runs/videos/optb_8m.mp4`。
第四条臂 `ref_run4`（按用户提供的最新参考配置：z 窗 [0.06,0.10]、h0=0.0、σ 与熵按参考档）在 8.72M 步时
回报从 36 掉到 32.6、接触数 0.12→0.045、entropy 19.2 单调升高（策略退化），已 kill；曲线在
`runs/cube_grasp_z1_hand2/ref_run4/progress.csv`，录像 `runs/videos/ref_run4_5m.mp4` 显示手掌压住方块顶面、方块不动。

**诊断更新（2026-12-02）：手能抓住，卡住的是对位精度。** 早前"260+ 组姿态一组都提不起来、
物理上不可能"的结论**作废**——那是我的 oracle 里两处测量错误（抬腕用 qpos teleport 把抓握一步扯开；
腕高写成绝对值，把手指压进地板）。修正后（`scripts/oracle_grasp5.py` 的 `ik_safe` + 腕高 cube_z+0.09~0.12）：

- `scripts/oracle_grasp9.py` 36 组里 **8 组把方块抬过 5 cm**，最好 5.9 cm，保持 1 s 后仍在 4.5 cm 高。
- 同一配方扫 12 个方块初始位置：**3/12 成功**。成功组闭合时 3 个指尖接触、方块只被推 7–8 mm；
  失败组只 2 个指尖、方块被推 12–14 mm——**手落点偏 5 mm 就会把方块推走**。
- 动作通道不是瓶颈：手指全程只需 ~0.3 rad（6 步），动作不裁剪；走 `env.step` 与直接写 ctrl
  的轨迹完全一致（`.tmp/cmp_ctrl.py`）。

录像：`runs/videos/oracle_grasp.mp4`（脚本抓取，方块离地悬空）、`runs/videos/optb_8m.mp4`、
`runs/videos/ref_run4_5m.mp4`（学习到的策略，包住但不上抬）。完整数据见 [train.md](train.md) §5.1。

## 实验分支：改手部安装（v2，未训练）

`scripts/build_model.py` 现在支持环境变量覆盖安装朝向与输出路径，可生成第二套场景：

```bash
ARM_HAND_OUT=model/scene/arm_hand_v2.xml HAND_MOUNT_QUAT="0.70710678 0 0 -0.70710678" \\
  /d/conda/envs/robodog/bin/python scripts/build_model.py
```

v2 让手指朝下、掌心朝前，指尖落在 z≈0.00–0.03（穿地），home 需要整体抬高约 4 cm 才能用；
本轮只验证了「装配能建出来、接触几何变了」，未训练、未验证抓取，作为下一步的第一优先级。

## 本轮补充：奖励错位与示范链（2026-12-03）

- **奖励错位（关键）**：同一套奖励给"脚本专家抓+抬"打分为 **−52.6**，而"原地不动"是 **−48.1** ——
  抬升比不动更差，PPO 收敛到"贴住不抬"其实是正确最优解。根因是 `r_goal` 的 −0.88 偏置（−0.176/步）
  压过 airborne；描述字面 `clip(20·z, 0, 2)`（无额外权重）下抬升不划算。实验档把权重提到 **2.0** 后专家 **+18.5**、
  静止 **−78.7**，方向才对。但仅改奖励仍不够：从头训 3.67M 步（`fix2_8m`）反而远离方块。
- **示范链**：直写 ctrl 的 oracle 抬 5 cm 经 `env.step` 回放归零 → 管线每步只允许手指目标动 0.025–0.05 rad，
  追不上楔入动作；新增 `task.action.hand_scale=0.15` 后，管线内示范 **21/24 成功、最高 11.4 cm**。
  BC（mse 9.5e-4）16 回合里 **2 次抬起**（7.3 / 4.3 cm），录像 `runs/videos/bc_lift6.mp4`；
  再叠 3M PPO 精调后又退回"贴住不抬"。
- 结论：复现了训练全链路与奖励实现，**能力复现仍未达成**；瓶颈从"奖励错位"（已修）转到
  "接触丰富任务的探索与保持"。详见 [train.md](train.md) §8–§10。

## 代码结构与偏差

- 模块划分、一次 step 的数据流、配置分层、各入口命令：见 [doc/architecture.md](doc/architecture.md)。
- 与 `描述.txt` 的逐项偏差（15 条，标了"解释/偏差"和回退方式）：见 [doc/design.md](doc/design.md) §6。

主干与参考实现（`envs/env.py` / `envs/measure.py`）对齐：`task.action.scale = hand_scale = 0.01`、ctrl 插值锚回实测 q、
不裁采样动作；奖励为 8 项系数数组，`r_airborne_coeff` 第三档 2.0（= 20×z、clip [0,2] 的加权）。
两项实验性改动拆到 overlay：`configs/opt_hand.yaml`（手 0.15）、`configs/opt_airborne.yaml`（w 2.0）。

## 归档：示范 / BC / DAgger

2026-12-03 把示范、BC、DAgger 相关代码从 `src/` 和 `configs/cube_grasp.yaml` 移除（`src` 中已无
`demo_frames` / `demo_init_prob` / `bc_coef` / `set_demo` 等任何钩子），整套实现归档到
[archive/demo_bc/](archive/demo_bc/README.md)：

| 内容 | 位置 |
|---|---|
| 闭环专家 + 管线内示范采样（21/24 成功、11.4 cm） | `archive/demo_bc/scripts/demo_env.py`、`demo_collect2.py` |
| BC 训练 / 回放 / warmstart / DAgger | `archive/demo_bc/scripts/bc_*.py`、`dagger.py` |
| 实验配置（pipe50 / ft50b / demo_init / demo50 / finetune50） | `archive/demo_bc/configs/` |
| 三批示范数据 npz | `archive/demo_bc/data/` |
| 恢复钩子的原始代码块 | `archive/demo_bc/RESTORE.md`、`task_hooks.py.txt` |

剥离后回归：`contract_check` 14/14 PASS、`gate_extra` PASS、`smoke_env` 正常、32k 步训练冒烟通过
（progress.csv 不再有 `bc_loss` 列）。

### 修改 1：手部加权探索（rw20m_hg，20M）

`ppo.hand_std_gain = 2.0`（手 σ 0.368→0.736，臂不变），其余全同 `rw20m_fix3`。结果 **仍未抬起**：
末 200 迭代 ret +26.0、n_tip 1.73、r_contact 0.598、ever_lift 0、max_h 0；峰值 ret +29.2（12.3M）后熵继续升到 39.1、
策略退化。确定性 eval：final.pt +27.63、best.pt +31.62，everLift 均为 0。详见 [train.md](train.md) 第 19 节。

### 腕高项改为"高度正奖励 + 平滑下落惩罚"（2026-12-04）

`r_goal_height` 旧口径上界恒为 0（实测 97% 的步数等于 0，抬腕边际收益为 0）。新口径：
`bound·tanh((up·tanh(slope·(z−mid)) + down·(softplus_min(0,ẇ_z) − dead·tanh_gate))/bound)`，
抬腕能加分、下落仍被罚，三处硬 clip 换成 tanh 软饱和，梯度处处连续（门禁 M8 已验证）。
抬腕 1 cm 的边际收益由 0 变为 +0.05/步。详见 [train.md](train.md) 第 20 节。

### 高度项定标 + 20M 重训（`rw20m_h2`，2026-12-04）

- `r_goal_height_up [1,2,4]` 时策略学成"悬停在接触区上方 2 cm 拿高度分"（ret +32、n_tip 0.33、腕高钉在 0.14 m），已 kill；回退为 `[0.5,1,2]` 后重开 `rw20m_h2`。
- `rw20m_h2`：20,004,864 步 / 1221 迭代，末 200 ret **+37.95**、n_tip **2.87**、r_contact **0.742**（历次最好且无穿模水分）。
- 确定性评测 `--stage -1`：final.pt ret **+62.32**，everLift 0、max_h 0、success 0。`best.pt` 不可用（ret −54.79）。
- 录像 `runs/videos/rw20m_h2.mp4`：手包住方块四侧并保持，但方块全程贴地。
- 卡点已定位：`r_lift` 的门 `r_contact > 2.0` 物理上几乎不可达（3 指 ≈ 1.8），lift 通路等于常闭。详见 [train.md](train.md) 第 21 节。
