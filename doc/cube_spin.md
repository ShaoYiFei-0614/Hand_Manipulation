# cube_spin：无摄像机盲旋转方块

> 2026-12-08。代码 `src/tasks/cube_spin/task.py`（6 cm 基线）、`src/tasks/cube_spin/tripod_task.py`（3.5 cm 实验分支）、
> `src/tasks/cube_spin/palmup_task.py`（手心向上分支）；
> 配置 `configs/cube_spin.yaml`（WM 参考口径）+ `configs/cube_spin_train.yaml`（训练 overlay）+ `configs/cube_spin_tripod.yaml` + `configs/cube_spin_palmup.yaml`，
> 测试 `tests/smoke_spin.py`、`tests/reward_probe_spin.py`、`tests/reward_probe_tripod.py`、`tests/reward_probe_palmup.py`。

## 1. 目标与范围

在已有 Z1 六轴臂 + 悟机手 Hand2 右手（26 DoF = 臂 6 + 手 20）模型上，新建**手内操作**任务：

- 臂冻结在示范抓握位，只让 20 个手关节动作；
- 方块 6 cm × 6 cm × 6 cm、50 g，从“已经抓住”的状态开始；
- 目标是把方块绕世界 z 轴连续旋转，**不使用任何摄像机/深度/图像观测**；
- actor 只能看到本体感知（关节、速度、上一步动作、接触、指尖力），方块位姿只作为 critic 特权信息。

这是“盲旋转”的最小可训练版本：先验证任务/观测/动作/奖励/训练链路，再讨论连续旋转能力。
截至本文，**链路可用，连续旋转尚未学会**（见 §7）。

## 2. MDP

### 2.1 观测（95 维）

| 切片 | 维度 | 内容 | actor 可见 |
|---|---|---|---|
| 0:26 | 26 | 关节位置 q（臂 6 + 手 20） | 是 |
| 26:52 | 26 | 关节速度 q̇ | 是 |
| 52:72 | 20 | 上一步动作 last_action | 是 |
| 72:77 | 5 | 每指是否有接触 contact_any | 是 |
| 77:82 | 5 | 指尖力 / 5 N，clip [0,1] | 是 |
| 82:85 | 3 | 方块位置（特权） | 否 |
| 85:89 | 4 | 方块四元数（特权） | 否 |
| 89:92 | 3 | 方块线速度（特权） | 否 |
| 92:95 | 3 | 方块角速度（特权） | 否 |

`ppo.priv_start=82`、`priv_end=95`；Actor 输入 82 维，Critic 输入 95 维。接触/力来自 MuJoCo 接触与
`mj_contactForce`，不是视觉估计。

### 2.2 动作（20 维）

- 手关节**绝对目标偏移**：`target_hand = hand_ref + 0.4 · clip(a, -1, 1)`；
- EMA：`ema = 0.5 · target + 0.5 · ema`；
- 每个控制步把 ctrl 从上一条指令 `_ctrl_start` 线性插值到 `_ctrl_goal`，`frame_skip=10`；
- 臂 6 维不动作，`target[:6] = arm_ref`；
- `hand_abs_scale=0.4`，即 1 个动作单位最多让手关节目标偏 0.4 rad。

插值起点锚在**上一条指令**而不是实测 q：否则每个控制步第 1 个 substep 会把 PD 误差清零、瞬间松开方块
（实测 38 步内滑落）。

### 2.3 reset

- 从 `archive/demo_bc/data/bc_demos50.npz` 的 5 个 hold 帧（1865/1867/1869/1871/1875）取 qpos；
- 臂位 `arm_ref` 取该帧前 6 维并 clip 到指令限位；
- 手型 `hand_ref` 取该帧的 `ema` 手部 20 维，再给 13 个屈曲关节加 `squeeze_offset=0.15`；
- 方块 yaw ±3° 噪声、10 步 settle；
- settle 后记录 `_pose_ref`（hand_pose 参考）、`_p0`、`_R0`。

这 5 帧是掌根+手指的 power grasp：掌根/腕部连杆与手指一起把方块夹住，**不是指尖对捏**。

## 3. 奖励（WM-Craftnet 口径）

来源：`.tmp/upstream/wm_rotation.py` 的 `compute_hand_reward_finger`（约 2279 行）与
`.tmp/upstream/rotation.yaml`；旋转增量来自 `.tmp/upstream/spin_reward_utils.py`。

每控制步直接相加 13 项，最后 `clip(sum, -20, 20)`；失败/超时的一次性罚分在 clip 之后加，不乘
`step_coeff`（本任务也没有 step_coeff）。

| 项 | 实现 | 默认系数 |
|---|---|---|
| `spin` | `spin_coef · gate · clip(Δθ_axis·20, -6.28, spin_max_rate)` | 1.0；max 2.0 |
| `axis_dev` | `-axis_dev_coef · offaxis²` | 0.001 |
| `vel` | `vel_coef · ‖v_cube‖` | -0.1 |
| `contact` | `contact_coef · min(ncon_cube, 5)` | 0.0 |
| `dist` | `-finger_coef · mean(clip((d_tip - 0.025)/0.03, 0, 1)²)` | 0.1 |
| `torque` | `torque_coef · Στ²`（手部执行器） | -0.003 |
| `work` | `work_coef · Σ\|τ\|·\|q̇\|` | -0.003 |
| `action` | `action_coef · Σa²` | -0.002 |
| `control` | `control_coef · ‖target_hand - q_hand‖` | -1.0 |
| `hand_pose` | `hand_pose_coef · exp(-‖q_hand - q_ref‖²)` | 1.5 |
| `obj_pos` | `-obj_pos_coef · ‖p_cube - p0‖²` | 100.0 |
| `finger_force` | `-coef · (exp(alpha·mean(relu(f - 2N))) - 1)` | 0.9；alpha 0.01 |
| `palm` | `-palm_contact_coef · n_palm` | 0.0 |

其中 `Δθ_axis` 是相对上一控制步的方块旋转沿世界 z 的分量：

```
relative = R_curr @ R_prev.T
aa = axis_angle(relative)
along = dot(aa, axis)
offaxis = ‖aa - along·axis‖
Δθ_axis = along * 20
```

因此绕轴 90° 的 along=31.4159（clip 到 2.0），off-axis 90° 的 offaxis=31.4159。

### 3.1 与上游的差异

1. **`spin_min_contacts=2`**：只有方块仍有 ≥2 个接触体时才给 spin。上游没有这个门；照搬会让策略把方块
   甩出去、在空中自旋刷分（36 组动作扫描里 yaw>30° 的组合都是脱手后的空中自旋）。
2. **`hand_pose` 参考**：用 reset settle 后的抓握姿态，而不是默认张开手型。任务从“已经抓住”开始，
   用上游默认手型会把 1.5 的奖励变成与任务无关的常数偏置。
3. **训练 overlay**：`no_spin_steps=1000`（> episode 500）。base 的 0.5 rad/s × 60 步会让稳定持握
   在 1.2 s 被 -50 判死，PPO 无法学握持；overlay 同时放大 spin（10×）、缩小控制/力矩/动作罚、关 hand_pose。

### 3.2 终止

| 条件 | 判据 | base 罚分 | overlay |
|---|---|---|---|
| cube_slip | `‖p - p0‖ > 0.06` 或方块最低角 z < 0.005 | -50 | -100 |
| cube_tilt | 方块指定轴相对世界 z 的倾角 > 0.4π | -50 | -100 |
| no_spin | 沿轴角速度 < 阈值持续 N 步 | 0.5 rad/s × 60 步，-50 | 0.1 rad/s × 1000 步，-100 |

episode 长度 500 控制步 = 10 s（50 Hz）。

## 4. 代码结构

| 文件 | 作用 |
|---|---|
| `src/tasks/cube_spin/task.py` | `CubeSpinTask`：观测/动作/奖励/终止/reset；556 行 |
| `src/tasks/base_task.py` | 关节/site/body 索引、ctrl、pose preset（继承） |
| `src/envs/mujoco_env.py` | frame_skip 循环、ctrl 插值、奖励项/one-time 汇总 |
| `configs/cube_spin.yaml` | WM 参考配置 |
| `configs/cube_spin_train.yaml` | 训练可行性 overlay |
| `tests/smoke_spin.py` | L0：维度、reset、零动作、随机动作、奖励一致性 |
| `tests/reward_probe_spin.py` | L2：spin 几何、逐项手算、接触门、特权切分 |

注册表通过 `src/tasks/__init__.py` 的 `register("cube_spin", CubeSpinTask)` 接入 `MujocoEnv`。

## 5. 配置

参考配置的核心值（完整见 `configs/cube_spin.yaml`）：

```yaml
env:
  timestep: 0.002
  frame_skip: 10            # 控制 50 Hz
  max_episode_steps: 500
task:
  action: {hand_abs_scale: 0.4, ema_alpha: 0.5}
  reset: {frames: [1865,1867,1869,1871,1875], yaw_noise_deg: 3.0,
          settle_steps: 10, squeeze_offset: 0.15}
  reward: {spin_coef: 1.0, spin_max_rate: 2.0, spin_min_contacts: 2,
           control_coef: -1.0, hand_pose_coef: 1.5, obj_pos_coef: 100.0}
ppo:
  priv_start: 82
  priv_end: 95
```

训练时叠加 `configs/cube_spin_train.yaml`（spin 10、control -0.002、hand_pose 0、no_spin 1000 步等）。
`train.best_metric: spin_score = |spin_deg|·(1-drop)`，避免选中“转得多、掉得狠”的 ckpt。

## 6. 门禁与复现

```bash
# L0：参考配置（会按 no_spin 60 步终止，验证终止逻辑）
python tests/smoke_spin.py

# L0：训练配置（500 步不因 no_spin 终止）
python tests/smoke_spin.py configs/cube_spin_train.yaml

# L2：spin 几何/逐项手算/接触门/特权切分
python tests/reward_probe_spin.py

# 训练
python -m src.train.train_ppo --config configs/cube_spin.yaml configs/cube_spin_train.yaml \
  --num-envs 8 --total-steps 500000 --tag spin_pilot
```

实测：

- obs 95 / act 20 / dt 0.02；
- 零动作 60 步（overlay）漂移 0.0104 m、cube_z 0.0748、`r=+0.065`；
- 随机动作 200 步 0.89 ms/step、臂最大偏移 0.0087 rad；
- `reward_probe_spin.py`：z 90° along=31.415927/off=0；x 90° along=0/off=31.415927；
  actor 82/critic 95；ncon=0 → spin=0；世界 z 5° → spin=1.745329。全部 PASS。

## 7. 实验记录（2026-12-08）

### 7.1 PPO pilots

| 批次 | 预算 / 停止点 | 关键改动 | 末段 | 结论 |
|---|---|---|---|---|
| pilot1 | 200k / ~90k | WM 默认 + 接触门 | len 450–477，drop .5–.9，spin 2–6°，ret −60…−76 | 不学旋转 |
| pilot2 | 300k / 160k | spin 5、control −0.01、vel −0.05 | spin 18.6°，drop .824，len 272，ret −31 | 提前掉落套利 |
| pilot3 | 300k / 60k | 失败罚 −100、动作/力矩罚缩小 | spin 2–15°，drop .5–.9，ret −60…−82 | 仍不学握持 |
| pilot4 | 500k / 140k | contact 0.02 + spin 10 + 失败 −100 | drop 1.0，spin 2–4°，ret −95 | 探索崩溃 |

pilot2 的算术根因：稳定持握每步约 -0.08（500 步 ≈ -40），转 15° 的 spin 约 +26，提前失败只付 -20 且
reset 后重新获得 spin 机会 —— “转一点就掉”回报更高。pilot3/4 把失败罚提高到 -100 后，策略反而更快掉，
说明加大 spin/失败权重不会产生“保持接触 + 相对转动”的探索。

### 7.2 物理诊断

1. **掌根 power grasp 绕 z 被摩擦锁死**：36 组手指步态（opposed/pinky × offset .1/.15/.2 ×
   scale .2/.3/.4 × amp .7/1.0）中 yaw>30° 全部滑落；只有 offset .15/.2 + scale .2 + opposed amp .7
   活 250 步，但 yaw 仅 -0.4°/0.0°。低摩擦掌面 0.3–0.9 在 500 步内也掉，1.0 以上才稳。
2. **手不够大**：20 关节差分进化最大拇指-食指间距 0.047 m（无约束网格 0.057 m），6 cm 方块无法对捏。
3. **3.5 cm 方块 + tripod 指尖抓握**：目标式 IK 残差拇指 1.4 mm、食指 2.2 mm、中指 16.6 mm；
   固定 ctrl 500 步 palm 接触 0，接触含拇指/食指/中指/环指，方块留在手里，但开局下滑 2.3–3.5 cm
   到稳定位置。已实现为 `cube_spin_tripod` 分支并验证 500 步稳定（§8.1）；可旋转性仍未解决。
4. **零动作基线**：12 回合（squeeze_offset 0.1）有 3 次在 405/426/433 步 cube_slip；
   5 帧 × 8 回合稳定性矩阵：offset .15 为 0/8 失败，offset .2 为 2/8。

## 8. 结论、局限与下一步

### 8.1 3.5 cm tripod 分支（已实现）

代码 `src/tasks/cube_spin/tripod_task.py`（registry `cube_spin_tripod`），配置 `configs/cube_spin_tripod.yaml`，
测试 `tests/reward_probe_tripod.py` 与 `tests/smoke_spin.py configs/cube_spin_tripod.yaml`。

- 几何：cube half 0.0175 m（3.5 cm）、mass 0.0099248 kg、I=m(2a)²/6；`bind` 时改 geom size/body mass/inertia。
- reset：读取 `archive/demo_bc/data/tripod_reset.npz` 的 s=0 qpos（拇指/食指/中指围住方块），
  `hand_ref=q[6:26]+0.2·flex_mask`，settle 10 步；不再从 demo hold 帧开局。
- 旋转轴：`spin_axis_mode=object_x`，取 reset 时 `R0[:,0]`（拇指-食指连线，coin spin）；`tilt` 用
  `axis_body=R0.T@spin_axis`，所以绕该轴转动不触发 tilt。
- 动作：`hand_abs_scale=0.2`（3.5 cm 方块用更小的手部步长），reward 仍继承 WM 默认 13 项。

实测：

| 项 | 结果 |
|---|---|
| L2 `reward_probe_tripod.py` | PASS；half .0175、palm 0、ncon 14、五指尖力合计 6.0 N；5° 绕 `spin_axis` 的 along=1.745329、off≈0 |
| 零动作 60 步 | 漂移 0.0057 m、cube_z 0.0856、r=+0.812（base reward） |
| 零动作 500 步 | 到 episode trunc 未滑落，漂移 0.0049 m、z 0.0857、palm 0 |
| 开环正弦步态（7 种，A .35、周期 50、250 步） | 净 spin 5.1–7.5°，与零动作基线 6.6° 同级，无净旋转 |
| 10k PPO（4 envs，tag tripod10k） | 19.2 s；len 500、drop 0、ret +404、spin_deg 6.7–6.9°；只学会持握 |

结论：tripod reset 解决了“开局下滑”，palm 接触为 0，方块由拇指/食指/中指/环指围住；但现有手型下
没有找到能产生连续净旋转的开环步态，强制 IK 也在 ~1.1 s 内把方块推掉。该分支可作为 **BC/示教或触觉课程**
的平台，不能当作“已能旋转”的结果。

视频证据：`python scripts/record_spin_video.py --max-steps 500` 输出 `runs/videos/cube_spin_status.mp4`
（左 6 cm `e2e20k/final.pt`，右 3.5 cm `tripod10k/final.pt`，25 fps、固定 seed、确定性 mean action）。
500 步实测：6 cm spin −3.17°、z 0.069、palm 2、ret +0.69；tripod spin +6.65°、z 0.086、palm 0、ret +404.5。
两者都未掉落，但角度都停留在开局瞬态附近——**视频展示的是“稳定持握、无净旋转”的当前状态**。

**已交付**：6 cm 基线任务、3.5 cm tripod 实验分支、WM 奖励逐项移植、接触门、82/95 特权切分、L0/L2 测试、
训练链路（含 Windows 单进程 `SerialVecEnv` 回退）、4 个 pilot 与 tripod 10k 的完整记录。

**局限**：

- 连续盲旋转未学会；所有 pilot 的 drop 都在 .5–1.0，tripod 10k 的 drop 0 但 spin 只有 6.7–6.9°，不能当能力证据；
- 6 cm 方块 + 掌根 power grasp 在当前手型/摩擦下物理上难以绕 z 旋转；3.5 cm tripod 能稳定夹住，但开环/IK 仍转不动；
- critic 用了方块特权信息；actor 是纯本体感知，但“盲”的难度也意味着没有视觉纠错；
- 单 seed、短预算（≤500k），不是统计结论。

**下一步（按优先级）**：

1. 在 tripod 平台上做 demo/BC 或 tactile 课程（现有 hand_ref/squeeze 已稳定），而不是从零 PPO 直接学旋转；
2. 降低持握每步成本（control/hand_pose/obj_pos 重标定）或加“活到回合末”的终局奖励，消除提前掉落套利；
3. 若仍无探索，再考虑触觉课程/更强示教，而不是继续加 PPO 预算。

### 8.2 手心向上 palm-up 分支（2026-12-08）

代码 `src/tasks/cube_spin/palmup_task.py`（registry `cube_spin_palmup`），配置
`configs/cube_spin_palmup.yaml`，模型 `model/scene/arm_hand_palmup.xml`，测试
`tests/reward_probe_palmup.py` 与 `tests/smoke_spin.py configs/cube_spin_palmup.yaml`。

- 模型：`scripts/build_model.py` 新增 `--hand-mount-quat` / `--object-pos`；palm-up 用
  `--hand-mount-quat "0.5 0.5 -0.5 -0.5"`，实测掌心法线 `(-0.070, 0, 0.998)≈+z`、手指方向
  `(0.998, 0, 0.070)≈+x`。方块初始 `[0.56, 0, 0.238]`，落在掌心后约 `[0.534, 0.013, 0.225]`。
- reset：模型 keyframe 的 home 臂位 + 手型；13 个屈曲关节加 `hand_flex_offset=0.45`，yaw ±5°、
  位置 ±2 mm，settle 600 步；之后记录 `_pose_ref/_p0/_R0`，奖励和观测完全继承 `cube_spin`。
- L2：palm 接触 2、ncon 14、5 指均有接触；零动作 500 步到 trunc 未掉落，漂移 0.0199 m、
  z 0.2227、spin −3.18°；与 6 cm 掌根抓握相比，方块不再被掌根压住，五指可从上方围住。
- 开环步态：零动作 500 步 spin 3.65°；大幅正弦步态（A .35–.96、f .23–.93 Hz）能瞬时转 20–37°，
  但全部在 76–404 步 `cube_slip`。稳定持握仍不等于可旋转。
- 100k PPO（8 envs，tag palmup100k）：12 iter、157.0 s；训练随机动作 drop .92–1.00，spin 12–14°；
  确定性 best/final 500 步到 trunc、未掉落，ret −144.9/−142.5、spin 2.22°/2.29°、z .2229/.2227、
  ncon 11、palm 4。只学会持握，没有净旋转。
- 结论：palm-up 是物理上更合理的“掌托 + 五指围住”平台，L0/L2 与 100k PPO 链路均通过；
  但和 6 cm 掌根抓握一样，策略只学会稳定持握，连续盲旋转仍未学会；下一步仍应走示教/BC 或触觉课程。

## 9. 相关文档

- 奖励逐项与工程细节：`README.md`「cube_spin」节
- 训练报告：`train.md` §34
- 3.5 cm tripod 分支：`src/tasks/cube_spin/tripod_task.py`、`configs/cube_spin_tripod.yaml`、`tests/reward_probe_tripod.py`
- 手心向上 palm-up 分支：`src/tasks/cube_spin/palmup_task.py`、`configs/cube_spin_palmup.yaml`、`model/scene/arm_hand_palmup.xml`、`tests/reward_probe_palmup.py`
- 教训：`experience.md`「2026-12-08 盲旋转 cube_spin」
