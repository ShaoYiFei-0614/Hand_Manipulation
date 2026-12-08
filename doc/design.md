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

### 3.1 手部绝对模式（`task.action.hand_abs`，2026-12-05）

增量式下，任何**常值**手部动作都会被 EMA 拉回"当前姿态 + 一点增量"：维持一个闭合握姿需要策略每步持续输出
|a|≈2–4（实测 手 2.5–4.2、臂 1.4–2.3），远超 PPO 初始 N(0,1) 的探索范围。`configs/handa.yaml` 因此只在**手部 20 维**改成绝对目标：

```
target[0:6] = q_now[0:6] + 0.01  * a[0:6]        # 臂：仍增量式
target[6:26] = hand_ref + hand_abs_scale * a[6:] # 手：绝对，hand_abs_scale = 0.7
```

- `hand_ref` 在 `reset()` 里取 `np.clip(qpos[6:], cmd_lows[6:], cmd_highs[6:])`：**含** `hand_pregrasp`（0.15）偏移，**也含** joint_noise；reset 后 `q[6:] == hand_ref` 逐位成立。
- `settle_steps > 0` 时 settle 之后用实测 q 重设一次；`demo_init_prob` 抽到示范帧时用示范帧 `ema[6:]` 重设（否则 `a=0` 会把手指拉回复位姿态）。
- `hand_ref is None` 时直接抛 `RuntimeError`，不静默退回增量式。
- EMA(0.5) 与 frame_skip 插值仍然作用在目标上（所以"目标稳"≠"手稳"，接触 stall 可达 0.55 rad）。
- **`a=0` 是预抓姿态，不是闭合**；均匀正 a 也不是闭合方向（`thumb_cmc_abd` 已经是 −1.131 外展），闭合必须由策略按关节学出来。
- 探索尺度：手部 1σ = 0.7358（log_std −1+ln 2），乘 `hand_abs_scale` 后 1σ 目标偏移 **0.515 rad**；`a=±3` 才覆盖 ±2.1 rad 满行程，20 个手关节里 16 个需 `|a|>2` 才触到一侧限位。
- 默认 `hand_abs: false` 与旧版**逐位一致**（`tests/gate_extra.py` M11 第一条锁死）。

## 4. 奖励（参考实现 `envs/reward.py` 口径）

8 项 + grip（合计 9 项，grip 默认系数 0），每项系数是**长度 = 阶段数的数组**（`task.reward.r_*_coeff`），按当前阶段取列加权求和，
再乘 `step_coeff = 500/(250·10) = 0.2` 并 `clip ±20`。`r_goal` 自身由四项相加：

| 项 | 公式（`half` = 方块半边 0.03） |
|---|---|
| goal_xy | `-clip(max(0, ‖wrist_xy - (cube_x-0.08, cube_y)‖ - r_goal_dead)/0.05, 0, 1)` |
| goal_quat | `-clip(2·arccos(clip(\|<wrist_q, goal_q>\|,0,1))/π, 0, 1)`，goal_q=[0.4930,-0.5069,-0.5068,0.4931] |
| goal_z | `tanh(80·(z_err-0.06)) - tanh(80·(z_err-0.12)) - 0.88`，`z_err = wrist_z - cube_z` |
| goal_height | `bound·tanh(raw/bound)`，`raw = r_goal_height_up·tanh(slope·(wrist_z-mid)) + r_goal_height·(v_neg - r_goal_height_dead·g_low)`；`v_neg = -soft·log(1+exp(-ẇ_z/soft)) ≈ min(0,ẇ_z)`（softplus 平滑），`g_low = 0.5·(1+tanh(k·(0.07-wrist_z)))`（tanh 门控）。高度项单调递增、可正可负（mid=0.12 m 过零），下落仍被罚；三段全部 C∞，软钳位代替硬 clip，梯度处处连续 |
| reach | `-(1-exp(-mean(d)²/0.06))`，`d` = 指尖到方块表面各轴超出量（盒内取 0） |
| contact | `0.6·n_tip + 0.25·n_mid + 0.1·clip(Σpen/0.005,0,1)`，clip [0,3]；pen 逐指求和、中节 ×0.5 |
| contact（`contact_side_only: true` 时） | 同上公式，但 `n_tip` 改数**有侧向接触**的手指（`side_normal` 非零），`n_mid=0`，`Σpen` 用 `side_pen`：压顶（`|n_z|/|n| ≥ grip_side_dot`）完全不计。阈值 `grip_side_dot` 默认 0.6；`configs/noup2side3.yaml` 降到 **0.2**，只认真正水平的侧向接触（0.6 会把"压方块上棱"的斜向接触，法线带 +0.4~+0.6 z 分量，也算侧向）。默认 false ⇒ 历史口径逐位不变（M13/M15） |
| grip | `0.15·min(Σw,2) + 1.0·max(w_i·w_j·opp)`（0~1.3），w = clip(穿透/0.5mm, 0, 1)。侧向 = 方块外法线 `|n_z|/|n| < grip_side_dot`（默认 0.6，`configs/noup2side3.yaml` 收紧到 0.2）；穿透用平滑权重（实测静止接触 0.03–0.1mm、真挤压 ≥0.2mm，0.5mm 拿满；硬门 1mm 会让 r_grip 恒 0——grip1b 实测）。max_opp = 两指水平法线点积取负后的最大值（0~1），按两侧权重缩放。"压顶"（+z 法线）不算侧向，压顶再多也是 0。侧向接触**单独缓存**（`side_normal`/`side_pen`，`_note_contact` 记账），同指顶面接触更深也不吞侧面。量级（step 0.2 / contact 0.5）：两指同面 w=1 → grip 0.06/步，合计 **0.188 < 三指压顶 0.190**；对向 opp=1 → 0.26/步以上。系数 `r_grip_coeff` 默认 0.0（不覆盖时恒 0 且不调用 `grip_term`，与旧口径逐位一致），`configs/grip.yaml` 置 1.0。已知漏判：掌面接触不计、相邻面 90° 夹持 opp=0 |
| shape（`r_shape_coeff` 非 0 时） | 手形塑形项（默认系数 0 ⇒ 恒 0 且不调用 `shape_term`，与旧口径逐位一致，M20 锁死）。v4：`shape_term(tips, cube_p, cube_R, q_hand, side_mask)`，`side_mask` = 本步有侧向接触的 5 个指尖（必须 5 维）。`gate = clip(n_contact/2, 0, 1)`；`tip = mean_i exp(-(d_i/0.012)²)`（`d_i` = 指尖到"侧面中带" `|z|<0.012` 的最近距离，盒内用 `d_in=min(half-|x|, half-|y|)` 修正）；`cover = (n_face-1)/3`，**只数 `side_mask` 且 `d_i≤0.005` 的指尖覆盖的不同侧面数**（同面 0、两面 1/3、四面 1；封掉"其余指尖停 4.9 mm 外"白拿）；`pose = mean_j exp(-0.5·((q_j-μ_j)/0.45)²)`（μ = 示范 918 帧抬升段均值）；`raw = gate·(0.6·tip + 0.5·cover + 0.3·pose·tip) ≤ 1.4`（pose 乘 tip：指尖不贴面时 pose 不给分）。系数 2.0 时满分 2.0·1.4·0.2 = 0.56/步（仍低于 airborne 约 1.63）。目的：m03810；见 doc/batch_plan.md §20–§21、train.md §30–§31 |
| lift | `clip(25·sigmoid(r_contact_slope·chr·(r_contact-r_lift_gate))·chr, ±1)`，`chr = max(0,cube_z-0.03) - 0.01` |
| airborne | `clip(20·min_corner_z, 0, 2)` |
| lift/airborne 课程门（`lift_grip_gate: true` 时） | 正 `r_lift` 与 `r_airborne` 乘 `gate = clip(r_grip_raw/lift_grip_full, 0, 1)`（`lift_grip_full` 默认 0.6）；**负 `r_lift` 不打折**（否则"压顶不抬"因免罚变便宜）。默认 false ⇒ gate 恒 1.0、逐位不变（M18）；`lift_grip_latch: true` 时门改用本回合出现过的最大 grip（单调记忆，M19；doc/batch_plan.md §19.6），避免抬腕卸掉侧向接触的第一帧就把抬升奖励掐掉。用于课程「先夹持、后抬升」（doc/batch_plan.md §19） |
| move | `clip(-0.0015·(Σq̇² + Σ\|τ·q̇\| + Σa²), -1, 0)` |
| cube_move | `-clip(3-r_contact,1,2)·(max(0,‖v_xy‖-0.35) + 0.1·max(0,‖ω‖-8))` |
| hand_pos | `-clip(1.5·Σ_{angle<-0.3}(-(min(0,angle-init)+0.3))/14, 0, 1)` |

注意 `r_lift` 里的 `chr` 在方块贴地时为 −0.01，因此即使没有接触，`r_lift` 也是负的
（stage1 slope150 时 −0.238，第三档系数 2.0 时 −0.476/步；stage3 slope60 时 −0.192）。这是参考实现的字面行为：它是"没抬起来"的基线罚，
符号**始终**等于 `chr` 的符号（sigmoid>0），门 `r_lift_gate` 只缩放幅度、不改符号；`chr>0` 且门较松时幅度才够大。副作用：`∂lift/∂r_contact = 25·chr²·σ′·slope > 0`，`chr<0` 时罚额随接触增强而变小（slope60/gate1.5 下 rc 0→3 罚额 −0.178→−0.072，约 0.04/步，已接受）。门是配置项 `r_lift_gate`（默认 2.0）；实测 3 指接触的 raw `r_contact ≈ 1.8` 永远过不了 2.0（train.md §21.5），`configs/gate15.yaml` 因此把门降到 1.5 做第一批对照。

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
| `configs/gate15.yaml` | `task.reward.r_lift_gate: [1.5, 1.5, 1.5]`（抬升门 2.0→1.5；结果见 train.md §22） |
| `configs/hand0.yaml` | `task.reward.r_hand_coeff: [0, 0, 0]`（关掉手部姿态罚；结果见 doc/batch_plan.md §5） |
| `configs/grip.yaml` | `task.reward.r_grip_coeff: [1.0, 1.0, 1.0]`（夹持分；见 doc/batch_plan.md §5 B2） |
| `configs/demo1.yaml` | `reset.demo_frames: archive/demo_bc/data/bc_pipe50h.npz` + `demo_init_prob` 0.5/0.3/0.15 三档 + `r_grip_coeff 1.0`（示范起始态课程；见 doc/batch_plan.md §7、train.md §23） |
| `configs/noup2side.yaml` | `contact_side_only: true` + `r_grip_coeff 1.0` + `hand_abs 0.7` + `r_goal_height_up [0,0,0]`（侧向接触专用 contact；见 doc/batch_plan.md §12） |
| `configs/noup2side2.yaml` | 上面 + `grip_side_deep: true`（侧向接触按 rel_z 打折；§12.5） |
| `configs/noup2side3.yaml` | 上面换成 `grip_side_dot: 0.2`（只认水平侧向接触；§14） |
| `configs/noup2side4.yaml` | 上面 + `task.goal.yaw_free: true`（姿态项只比倾角、放开绕 z 的 yaw；§15） |
| `configs/noup2side5.yaml` | 上面去掉 `yaw_free`、改为 `task.goal.quat_free: true`（完全去掉姿态罚，腕可自由俯仰/滚转；手部安装**仍是 v1**；§17） |
| `configs/s05.yaml` | `task.action.scale: 0.05` + 顶层 stages 0.25/0.5/1.0（质量课程 12.5g→25g→50g；叠加法见 doc/batch_plan.md §18） |
| `configs/grip_a.yaml` | 课程 A：`r_grip_coeff [2,2,2]` + `r_lift_coeff/r_airborne_coeff [0,0,0]` + 三档 `mass_scale 0.25`（12.5 g，6M；§19） |
| `configs/grip_b.yaml` | 课程 B：`lift_grip_gate true` + `lift_grip_full 0.6` + `lift_grip_latch true` + `r_lift_coeff [2,2,2]` + `r_airborne_coeff [4,4,4]` + 质量 frac 0.55/0.80（20M 绝对预算；§19） |
| `configs/shape1.yaml` | 手形塑形：`task.reward.r_shape_coeff: [0.5, 0.5, 0.5]` + `train.total_steps: 30000000`（接在课程 B 之后，`--resume grip_b2/latest.pt`；见 doc/batch_plan.md §20、train.md §30） |
| `configs/shape2.yaml` | 手形塑形 v4（cover 只数 mask 内、pose 乘 tip）：`r_shape_coeff: [2.0,2.0,2.0]` + `train.total_steps: 36000000`（接在 shape1c 之后，`--resume shape1c/latest.pt`；见 doc/batch_plan.md §21、train.md §31） |
| `configs/robust1.yaml` | 域随机化（位置/尺寸/质量/初始 yaw）：`cube.x_range_full [0.47,0.63]`、`y_range_full [-0.09,0.09]`、`size_delta 0.0035`、`yaw_noise_full 0.785398`、`mass_scale_full [0.5,2.0]`；三档 `stages[].rand_scale 0/0.5/1.0`；8 个跨档 reward 数组钉成 parent 末期 stage3 常量（DR 与 reward 解耦）；`train.total_steps 50000000`（接 shape2/latest；见 doc/batch_plan.md §22、train.md §32） |
| `configs/noupdemo.yaml` | `arm_abs 0.15` + `hand_abs 0.7` + `r_goal_height_up [0,0,0]` + demo 起始态（§14.1，已判死） |
| `configs/handa.yaml` | `task.action.hand_abs: true` + `hand_abs_scale: 0.7` + `r_grip_coeff 1.0`（手部动作改绝对目标；见 doc/batch_plan.md §8、train.md §24） |
| `task.termination.reset_cube_in_place` | true：方块被推走/掉地时扣 −10·coeff 并原地重刷，不终止回合（参考实现同此） |
| `task.reset.hand_pregrasp` | **0.15**：reset 给 15 个屈曲手关节加固定角（半闭合起点课程，非示范）。0 = 参考口径 |
| `task.reset.home_joint_offsets` | **[0, 0, 0, 0, 0, 0]**：起始抬臂已上移到模型层（home keyframe 与 `home_pose` 的 joint2 由 2.33 改为 2.26，指尖 z 0.093–0.113 vs 方块顶面 0.06）。该键保留，可按实验覆盖 6 或 26 个关节值 |
| `ppo.hand_std_gain` | **2.0**：手部加权探索。手 20 维 log_std 加固定 `ln(gain)` 偏置（σ 0.37→0.74），臂 6 维不变；偏置为 `persistent=False` 的 buffer，旧 ckpt 仍能 strict 加载 |
| `task.cube.*_full` + `stages[].rand_scale` | 域随机化幅度与课程系数（缺省不覆盖 ⇒ 默认行为逐位不变）；`task.cube.size_delta` 为**半边长**增量，`mass_scale_full` 在 `reset` 的 `_resample_cube_params()` 里采样，尺寸/质量/惯量同步 `mj_setConst` |
| reset 净空保护 | 代码内建：`reset()` 末尾用 `_initial_penetration()` 查手/臂-方块接触，若 < −1 mm 则按 −0.015 rad 逐步减小 joint2（关节 2 减小 = 手腕抬高），最多 4 次；当前 home 下不触发 |

示范 / BC / DAgger 的整套**策略侧**钩子（`bc_coef` / `set_demo` / DAgger 脚本）仍在 `archive/demo_bc/`，
主干不再包含 BC 损失。

**例外（2026-12-05，B3）**：`reset.demo_frames` + `demo_init_prob` 已重新接回主干（`task.py` 的
`__init__` / `reset()` / `_on_stage_change()` 共约 30 行），只做"回合起始态"课程，不加 BC 损失：
按概率用示范帧（`archive/demo_bc/data/bc_pipe50h.npz`，4578 帧）的 `qpos/qvel/ema/lasta` 覆盖回合初态。
指标口径配套新增 `_lift_ref`：示范起始态回合若方块已在空中，`_lift_ref` 记该高度，
`ever_lift` / `_max_h` / `_ep_max_h_rel` 都只算**在此基础上的新增抬升**（否则第一步就白拿 `ever_lift=1`，
第一批 demo1 实测 0.156 就是这样来的）。默认配置（无 `demo_frames`）下 `_lift_ref=0`，历史口径逐位不变。
示范侧实测结论见 `archive/demo_bc/README.md` 与 `train.md` §9：管线内示范可抬 11.4 cm，
纯 BC 16 回合 2 次抬起（7.3 cm），BC+PPO 精调会退回"贴住不抬"。

## 8. 多物体抓取任务（object_grasp，2026-12-08）

目标：在**不改观测/动作/奖励/PPO**的前提下，把 `cube_grasp` 推广到香蕉、苹果、水瓶、被子四种几何，
验证同一策略与课程能否跨物体复用。新增代码只有任务子类与配置 overlay，物理仍是 26 自由度臂+手。

### 8.1 模型生成

`scripts/build_model.py` 增加 `OBJECTS` 表与 `--object {cube,banana,blanket,apple,bottle,all}`：
cube 仍写 `model/scene/arm_hand.xml`（保持历史逐位一致），其余写 `model/scene/arm_hand_<name>.xml`。
几何语义（`task.object.geom_type/size`）：

| geom_type | size 含义 | 例子 | MuJoCo geom_size |
|---|---|---|---|
| box | 三个半边长 | cube .03/.03/.03；blanket .09/.065/.012 | 原样 |
| ellipsoid | 三个半轴 | apple .035/.035/.032 | 原样 |
| capsule | **[半长 L, 半径 r]**（全长 2L+2r） | banana L .09 r .026；bottle L .06 r .03 | **(r, L)**，任务侧 [L,r,r] 写入时翻转 |

banana/bottle 用 `geom_quat` 绕 y 转 90°，让胶囊轴沿世界 x 躺平。非 cube 物体的 body/joint/geom
统一命名 `obj/obj_free/obj_geom`，避免把"cube"语义写死进场景。

### 8.2 任务子类

`src/tasks/object_grasp/task.py`：`ObjectGraspTask(CubeGraspTask)`，`@register("object_grasp")`。
`__init__` 把 `task.object` 深拷贝后合并进 `task.cube`（object 优先），并把 `robot_cfg.bodies.cube`
指到 `object.body`（默认 `obj`），因此 `bind()` / 接触映射 / reset / 奖励全部沿用基类。
`cube_min_corner_z`、`tip_dist_to_cube_surface`、`shape_term`、`_apply_cube_params` 按 geom_type 分支：
box 用半边长投影；ellipsoid 用径向近似 `r·(1-1/s)`；capsule 用"点到轴线段距离 − r"。
尺寸 DR 对三种几何都按 `half/half0` 等比缩放三个半轴（胶囊同时缩放 L 与 r）。

### 8.3 配置链与不变量

四个 overlay：`configs/object_{banana,blanket,apple,bottle}.yaml`，必须与
`cube_grasp + grip_b + shape2 + robust1` 五文件链合并（object 只覆盖 `task.object` / `env.model_path` /
`run.name|out_dir` / `ppo.init_from` / 三段 stages），奖励系数、动作尺度、PPO 超参与 cube 完全一致。
`init_from` 固定为 `runs/cube_grasp_z1_hand2/robust1/final.pt`，作为"同一先验、不同物体"的受控起点。

### 8.4 已知口径问题

- `success = max_h > 0.02` 对半径 2.6 cm 的香蕉、厚度 2.4 cm 的被子过松：顶翻/击飞也会过线。
  报告须同时给 `success_strict = (lift==1 且 holdEnd>=0.05)` 与 `lift_then_drop`。
- ellipsoid 表面距离是径向近似（非精确最近点）；capsule 的横惯量用圆柱公式 `I_x=0.5mr²`。
  两者只影响塑形项与动力学近似，不影响运动学/接触。
- `ever_lift` 与 `max_h` 是两套判据，曾出现 `max_h .176 / ever_lift 0` 的回合，诊断时必须并列看。
