# 设计说明：Z1 + Hand2 方块抓取

本文记录 `描述.txt` 规格的落地方式、实现中必须自行裁决的歧义，以及与描述字面不一致的地方。
每条差异都给出理由与是否可配置开关。

## 1. 模型

- `scripts/build_model.py` 用 `xml.etree` 把 `mujoco_menagerie/unitree_z1/z1.xml` 与
  `wuji-description/hand2/hand2_2/body/mjcf/right.xml` 拼成 `model/scene/arm_hand.xml`，一并加入地面、方块、
  26 个位置执行器与 home 关键帧。产物可随时重跑重建，不做手改。
- 手挂到 `link06`：`pos="0.051 0 0" quat="0.5 -0.5 -0.5 0.5"`。这个四元数是实测反推的：手局部坐标手指沿 -z、
  横向沿 x、掌心法线 +y；要让掌面朝下（世界 -z）且手指朝 +x 前伸，需要 120° 旋转。
- 执行器：Z1 六轴 `gainprm=1000, biasprm="0 -1000 -100"`（position，kp=1000 kv=10）；手保留上游
  `position` 执行器与各自 kp/kv（0.18–0.69 / 0.008–0.031）。
- 方块：free joint，半边 0.03、mass 0.05、condim=6、friction `0.6 0.05 0.0005`。
- 物理：timestep 0.002、integrator implicitfast、frame_skip 10 → 控制周期 0.02 s、回合 250 步 = 5 s。
- `compiler autolimits="true"` 必须开，否则带 range 的关节会报 "joint has range but not limited"。

## 2. 观测（122 维 / actor 112 维）

| 切片 | 内容 |
|---|---|
| 0:26 | 26 个关节角（臂 6 + 手 20，按 `configs/robot_wuji2.yaml` 的 joints 顺序） |
| 26:52 | 关节速度 |
| 52:67 | 5 个指尖 site 位置（拇指/食指/中指/无名/小指） |
| 67:70 | 方块位置 |
| 70:74 | 方块四元数 |
| 74:77 | 方块线速度（**仅 critic**） |
| 77:80 | 方块角速度（**仅 critic**） |
| 80:84 | 方块四元数去符号（`q if q[0]>=0 else -q`，**仅 critic**） |
| 84:110 | 上一步动作 26 |
| 110:115 | 5 指是否接触方块 |
| 115:118 | 腕部位置 |
| 118:122 | 腕部四元数 |

actor 的 112 维 = `obs[:74] + obs[84:]`（即切掉私有段 74:84 的正向观测）。

## 3. 动作

`target = q_now + 0.01 * a` → 按关节限位 clip → EMA：`ema = 0.5*ema + 0.5*target` →
在 frame_skip=10 个物理步内把 ctrl 从**本步开始时的实测关节角** `q_now` 线性插值到 ema 目标（每步 1/10），然后 `mj_step`。

`ctrl` 起点必须是实测 `q_now`（参考实现 `start_pos = current_pos`），不能取上一条 ctrl：后者会让目标一路跑在实际位置前面、
跟踪误差累积（实测 home 静止 20 步偏差 0.0165 rad），臂力矩纹波从 0.09 N·m 放大到 2.5 N·m。
动作尺度 `task.action.scale = 0.01`（参考 `action_scale` 缺省值）；描述.txt 的 0.05 会把每步目标位移放大 5 倍，
臂抖动放大 ~37 倍、力矩纹波放大 ~16 倍。`hand_scale` 默认与臂相同；**2026-12-03 起解耦为 0.05**（手快 5 倍：闭合 1 rad ≈40 步，
臂仍 0.01 保平滑；0.01 时闭合要 200 步，`hand_scale` 过慢导致“接触满但抬不起”）。

注意这是**增量式**动作：零动作意味着"目标 = 当前关节角"，手臂在重力下会缓慢下沉
（实测 home 静止 20 步腕高 0.144 → 0.095 m）。这是规格本身的行为，也是"腕部下落惩罚"存在的原因。

## 4. 奖励（参考实现 `envs/reward.py` 口径）

8 项，每项系数是**长度 = 阶段数的数组**（`task.reward.r_*_coeff`），按当前阶段取列加权求和，
再乘 `step_coeff = 500/(250·10) = 0.2` 并 `clip ±20`。`r_goal` 自身由四项相加：

| 项 | 公式（`half` = 方块半边 0.03） |
|---|---|
| goal_xy | `-clip(max(0, ‖wrist_xy - (cube_x-0.08, cube_y)‖ - r_goal_dead)/0.05, 0, 1)` |
| goal_quat | `-clip(2·arccos(clip(\|<wrist_q, goal_q>\|,0,1))/π, 0, 1)`，goal_q=[0.4930,-0.5069,-0.5068,0.4931] |
| goal_z | `tanh(80·(z_err-0.06)) - tanh(80·(z_err-0.12)) - 0.88`，`z_err = wrist_z - cube_z` |
| goal_height | `bound·tanh(raw/bound)`，`raw = r_goal_height_up·tanh(slope·(wrist_z-mid)) + r_goal_height·(v_neg - r_goal_height_dead·g_low)`；`v_neg = -soft·log(1+exp(-ẇ_z/soft)) ≈ min(0,ẇ_z)`（softplus 平滑），`g_low = 0.5·(1+tanh(k·(0.07-wrist_z)))`（tanh 门控）。高度项单调递增、可正可负（mid=0.12 m 过零），下落仍被罚；三段全部 C∞，软钳位代替硬 clip，梯度处处连续 |
| reach | `-(1-exp(-mean(d)²/0.06))`，`d` = 指尖到方块表面各轴超出量（盒内取 0） |
| contact | `0.6·n_tip + 0.25·n_mid + 0.1·clip(Σpen/0.005,0,1)`，clip [0,3]；pen 逐指求和、中节 ×0.5 |
| lift | `clip(25·sigmoid(r_contact_slope·chr·(r_contact-2))·chr, ±1)`，`chr = max(0,cube_z-0.03) - 0.01` |
| airborne | `clip(20·min_corner_z, 0, 2)` |
| move | `clip(-0.0015·(Σq̇² + Σ\|τ·q̇\| + Σa²), -1, 0)` |
| cube_move | `-clip(3-r_contact,1,2)·(max(0,‖v_xy‖-0.35) + 0.1·max(0,‖ω‖-8))` |
| hand_pos | `-clip(1.5·Σ_{angle<-0.3}(-(min(0,angle-init)+0.3))/14, 0, 1)` |

注意 `r_lift` 里的 `chr` 在方块贴地时为 −0.01，因此即使没有接触，`r_lift` 也是负的
（−0.238，第三档系数 2.0 时 −0.476/步）。这是参考实现的字面行为：它是"没抬起来"的基线罚，
只有 `chr>0` 且 `r_contact>2` 时才转正。

**缩放规则**：稠密 8 项加权求和后 `× step_coeff` 并 `clip ±20`，其中
`step_coeff = 500/(max_episode_steps·frame_skip)` 由代码按当前回合长度现算（改 250 步为别的值时分数量级不变）。
失败罚与超时结算属于**一次性事件**，直接加到已 clip 的 reward 上，**不乘 step_coeff、不进 clip**
（否则 250 步摊薄后 −10 会变成 −2，与"每回合一次"的语义不符）。

终止/超时：
- 失败：`‖cube_xy - spawn_xy‖ > r_cube_ofr_distance` 或 `cube_z < 0.02` → 本步
  `reward += -10·r_cube_ofr_coeff`（在 step_coeff 之前，故实际 −2）、**原地重刷方块、不结束回合**。
- 超时 250 步：`reward += 100·r_maxHight_coeff·(s·episode_max_h + (1-s)·h_rel)`，
  `s = r_special_height`，在 clip 之内。
- 状态出现 NaN/Inf → 回合立即终止、该步 reward 0。

## 5. PPO

Actor / Critic 各自独立 MLP `[512, 256, 128]`，`Linear → LayerNorm → ELU`；actor 输出 26 维均值 +
可学习 `log_std`（初始 -1.0，clamp [-2.3, 0.3]）；critic 输出 1 维。正交初始化，actor 输出层 gain 0.01。
γ=0.998、λ=0.98、clip=0.2、value_clip=0.2、target_kl=0.02（超过立即中断本轮剩余 minibatch）、
entropy=0.005、value_coef=0.5、max_grad_norm=0.5、epochs=5、batch=512、lr=3e-4 线性退火到 10%、seed=823。
16 个环境 = 16 个 spawn 子进程（每个 1 env），rollout=1024，每 500k 步存 ckpt。

热启动：若提供 122 维输入权重的 checkpoint，则按列切掉 `[74:84]` 得到 112 维 actor 输入（`load_warmstart`）。

## 6. 与描述.txt 的偏差（当前状态）

奖励已按用户提供的参考实现（`envs/reward.py`）与系数表重写，以下只列仍然存在、必须自行裁决的差异：

2026-12-03 按参考 `envs/env.py` / `envs/measure.py` 对齐后，动作管线（尺度、ctrl 起点、腕速、接触观测、reset 采样、home 手指角度）已一致，
只剩以下可由实现者裁决的差异：

| # | 项 | 参考实现 | 当前实现 | 说明 |
|---|---|---|---|---|
| 1 | `respawn_cube()` | 未给实现 | 在 `cube_x_range`/`cube_y_range`/`cube_yaw_range` 内重随机并清速度 | 保留随机化，避免策略记住固定位置 |
| 2 | 回合最高高度 | `episode_max_height` | `max(0, cube_z - half)` 的回合峰值，重刷方块时清零 | 与超时结算同口径 |
| 3 | `reward_detail` | `step_coeff × 各加权项` | `info.reward_terms` 存**未乘** `step_coeff` 的加权项 | 便于 probe 直接读分项 |
| 4 | 仿真发散 | 返回 `-100, done=True` | 该步 reward 0 + 终止 | 罕见事件，不影响训练 |

已对齐项（2026-12-03）：动作尺度 0.05→0.01、ctrl 起点改为实测 `q_now`、腕速改用 `mj_objectVelocity`、
`contact_any` 去掉中节（= `tip | distal`）、reset 对 26 个关节统一加 ±0.03 噪声、方块采样 0.50–0.60 / ±0.05 / 无 yaw、
手部三指外展角对齐 `INIT_ANGLES`（index −0.12 / middle 0.00 / ring 0.08）、关闭 `clip_action`。

## 8. 历史优化档（已归档）

重写奖励前的那批 overlay（`opt_b`/`opt_c`/`ref_run4`/`ref_run5`/`spec_goal`/`stage_v1`/`stage_mass`/`fix2`）
覆盖的是旧嵌套键（`reward.goal.w`、`reward.airborne.w`、`reward.lift.h0` 等），在新 schema 下会**静默失效**，
因此整批移到 `archive/legacy_configs/`，只作为历史实验记录保留；对应结果见 [train.md](../train.md)。

`configs/` 现在只留：`cube_grasp.yaml`（基线，与参考实现一致）、`robot_wuji2.yaml`（机器人定义）、
`opt_airborne.yaml`、`opt_hand.yaml`（两个显式实验开关，见 §9）。


## 9. 实验开关（与主干解耦）

为保持主干与描述.txt 一致，实验性的动作尺度与奖励权重不再改默认值，而是放在 overlay 里：

| 配置 | 内容 |
|---|---|
| `configs/opt_airborne.yaml` | `task.reward.r_airborne_coeff: [2.0, 2.0, 2.0]`（基线现为 `[2.0, 4.0, 4.0]`；此 overlay 已过时，仅留作历史） |
| `configs/opt_hand.yaml` | `task.action.hand_scale: 0.15`（基线现为 0.05） |
| `task.termination.reset_cube_in_place` | true：方块被推走/掉地时扣 −10·coeff 并原地重刷，不终止回合（参考实现同此） |
| `task.reset.hand_pregrasp` | **0.15**：reset 给 15 个屈曲手关节加固定角（半闭合起点课程，非示范）。0 = 参考口径 |
| `task.reset.home_joint_offsets` | **[0, 0, 0, 0, 0, 0]**：起始抬臂已上移到模型层（home keyframe 与 `home_pose` 的 joint2 由 2.33 改为 2.26，指尖 z 0.093–0.113 vs 方块顶面 0.06）。该键保留，可按实验覆盖 6 或 26 个关节值 |
| `ppo.hand_std_gain` | **2.0**：手部加权探索。手 20 维 log_std 加固定 `ln(gain)` 偏置（σ 0.37→0.74），臂 6 维不变；偏置为 `persistent=False` 的 buffer，旧 ckpt 仍能 strict 加载 |
| reset 净空保护 | 代码内建：`reset()` 末尾用 `_initial_penetration()` 查手/臂-方块接触，若 < −1 mm 则按 −0.015 rad 逐步减小 joint2（关节 2 减小 = 手腕抬高），最多 4 次；当前 home 下不触发 |

示范 / BC / DAgger 的整套流程（脚本、配置、示范数据、恢复说明）已移到 `archive/demo_bc/`，
主干 `src/` 不再包含 `demo_frames`、`demo_init_prob`、`bc_coef`、`set_demo` 等任何钩子。
实测结论见 `archive/demo_bc/README.md` 与 `train.md` §9：管线内示范可抬 11.4 cm，
纯 BC 16 回合 2 次抬起（7.3 cm），BC+PPO 精调会退回"贴住不抬"。