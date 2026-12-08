# Z1 + 悟机手 Hand2 方块抓取（PPO 教师策略，纯 CPU）

复现 `描述.txt` 的任务：Unitree Z1 六轴臂 + 悟机手 Hand2 beta2 右手，从桌面上抓起 6cm × 6cm × 6cm 方块，
抬到 8cm 左右并保持。26 自由度（臂 6 + 手 20），单进程 16 个 MuJoCo 环境并行采样，PPO 在 CPU 上训练。

2026-12-08 起在同一套观测/动作/奖励/PPO 上增加 `object_grasp` 任务：香蕉、苹果、水瓶、被子四种几何
（`scripts/build_model.py --object`，见下文「多物体抓取任务」）。

![home 姿态](runs/frames/home_iso.png)

## 目录

```
configs/            cube_grasp.yaml（主配置，所有可调参数）、opt_b.yaml 等 overlay、object_{banana,apple,bottle,blanket}.yaml（多物体）、cube_spin.yaml + cube_spin_tripod.yaml + cube_spin_palmup.yaml、robot_wuji2.yaml（机器人索引表）
model/scene/        arm_hand.xml / arm_hand_<obj>.xml / arm_hand_palmup.xml（由 scripts/build_model.py 生成，勿手改）
mujoco_menagerie/   unitree_z1 原始模型（上游资产）
wuji-description/   悟机手 Hand2 right.xml（上游资产）
scripts/            build_model.py 拼模型 · record_video.py 出片 · record_spin_video.py 盲旋转对比出片 · monitor.py 训练监控 · slope_report.py 曲线斜率
                    probe_fk.py / probe_hand.py 建模期 FK 探针 · dump_model.py / test_render.py 调试
archive/demo_bc/    已从主干剥离的示范/BC/DAgger 实验（脚本 + 配置 + 示范数据 + 恢复说明）
src/tasks/          base_task.py（关节/site/body 索引层）· cube_grasp/task.py（122 维观测、26 维动作、8 项奖励、终止）· object_grasp/task.py（几何泛化子类）· cube_spin/task.py（95 维观测、20 维动作、WM 旋转奖励）· cube_spin/tripod_task.py（3.5 cm tripod 实验分支）· cube_spin/palmup_task.py（手心向上分支）
src/envs/           mujoco_env.py（frame_skip 循环 + ctrl 插值）
src/algorithms/     module.py（ActorCritic）· ppo.py（手写 PPO）· storage.py（GAE）
src/train/          train_ppo.py（入口）· vec_env.py（spawn 子进程向量环境）
src/utils/          config.py（YAML 深合并）· logger.py（progress.csv / episodes.jsonl）
tests/              smoke_env.py(L0) · contract_check.py(L1) · reward_probe.py(L2) · gate_extra.py(M1–M11) · eval_ckpt.py(L4)
                    smoke_spin.py / reward_probe_spin.py（cube_spin 的 L0 与奖励逐项探针）
                    reward_probe_tripod.py（cube_spin_tripod 的几何/reset/轴/奖励探针）
                    reward_probe_palmup.py（cube_spin_palmup 的掌心 up/接触/500 步稳定性探针）
```

## 仓库内容与上游依赖

本仓库只收录代码、配置、文档、测试与 `runs/frames/` 的少量结果图。以下内容**不入库**（见 `.gitignore`）：

- `mujoco_menagerie/`、`wuji-description/` —— 上游资产（各约 2.7 GB / 0.8 GB），克隆后补齐：

  ```bash
  git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git
  git clone --depth 1 https://github.com/wuji-technology/wuji-description.git
  ```

- `runs/` 下除 `frames/` 以外的训练产物（`*.pt`、progress.csv、录像），本地约 8 GB。

## 环境

纯 CPU，实测解释器 `D:\conda\envs\robodog\python.exe`（Python 3.10, mujoco 3.17, torch 2.14+cpu）。

```bash
python scripts/build_model.py          # 由上游 MJCF 拼出 model/scene/arm_hand.xml
python tests/smoke_env.py              # L0：维度/步频/观测有限性
python tests/contract_check.py         # L1：14 项接口契约（退出码 0 = 全过）
python tests/reward_probe.py           # L2：8 项奖励逐项手算对齐
python tests/gate_extra.py             # M1–M18：门禁/奖励项/接触缓存/绝对动作/侧向/姿态
```

## 训练

```bash
python -m src.train.train_ppo --config configs/cube_grasp.yaml --num-envs 16 --total-steps 8000000 --tag repro_8m
# 续训：--resume runs/cube_grasp_z1_hand2/repro_8m/latest.pt --total-steps 8000000
# 优化档（更小的抬升门槛 + 更小的探索噪声）：
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/opt_b.yaml --tag optb_8m
# 批量优化第一批（2026-12-05）：r_lift 门 1.5 / 关手部姿态罚
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/gate15.yaml --total-steps 20000000 --tag gate15
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/hand0.yaml --total-steps 20000000 --tag hand0

# grip1d：新增 r_grip 夹持项（0.15·Σw(侧向) + 1.0·w·对向度，w=clip(穿透/0.5mm,0,1)；系数 1.0，默认 0）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip.yaml --total-steps 20000000 --tag grip1d

# demo1d：示范起始态课程（用 bc_pipe50h.npz 的随机帧开局，prob 0.5→0.3→0.15）+ 同口径 r_grip
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/demo1.yaml --total-steps 20000000 --tag demo1d

# handa1：手部动作改"绝对目标"（a=0 即保持预抓姿态），手臂仍是增量式；历史基线不可比
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/handa.yaml --total-steps 20000000 --tag handa1
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/handa_demo.yaml --total-steps 20000000 --tag handad1

# noup1：关掉「腕高正奖励」（r_goal_height_up 2.0 -> 0，其余沿用历史基线）
# 腕高 0.212 -> +0.172/步 vs 0.114 -> -0.031/步，悬停比抓取多 0.20/步，而接触满分只有 0.18/步；
# 这是六轮实验「停在方块上方不下降」的算术根源（doc/batch_plan.md §10）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup.yaml --total-steps 20000000 --tag noup1

# noup2：noup 底座 + 手部绝对目标（hand_abs 0.7），手臂保持增量式（重力下垂是降腕通道）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup_handabs.yaml --total-steps 20000000 --tag noup2

# noup2grip：noup2 + r_grip 1.0（侧向接触 n_tip 4-5 / 侧向力只有 0.3-1.5 N，顶面被压 10 N；
# 缺的是"挤压"而不是抬升通道，见 doc/batch_plan.md §11）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2grip.yaml --total-steps 20000000 --tag noup2grip

# noup2side4：只认水平侧向接触 + grip_side_dot 0.2 + goal.quat.yaw_free（放开腕部 yaw）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2side4.yaml --total-steps 20000000 --tag noup2side4

# s05：动作尺度 0.05 + 质量课程 12.5g -> 25g -> 50g（复现旧版 0.05 成功案例的口径；见 doc/batch_plan.md §18）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2side4.yaml configs/s05.yaml configs/gate15.yaml --total-steps 20000000 --tag s05

# 课程 A（先夹持，6M）：grip 权重 2.0，lift/airborne 全关，方块 12.5 g —— 只在桌面上学对向夹住
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_a.yaml --total-steps 6000000 --tag grip_a

# 课程 B（后抬升）：从 A 的 latest.pt 续训；lift/airborne 正分乘 grip 门（clip(grip/0.6,0,1)），负 lift 罚不打折；质量 12.5→25→50 g；记忆门：本回合最大 grip 达到 0.6 后，抬升奖励整回合按满门算
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml --total-steps 20000000 --resume runs/cube_grasp_z1_hand2/grip_a2/latest.pt --tag grip_b

# 课程 B 延长（20M -> 24M，全程 50 g）：已得到 eval everLift 0.65 / success 0.60 / max_h 2.4 cm（见 train.md §29.10）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml --total-steps 24000000 --resume runs/cube_grasp_z1_hand2/grip_b/latest.pt --tag grip_b2

# 手形塑形 shape1c（24M -> 30M）：shape 奖励系数 0.5、侧向接触门（n_side>=2 才满门），从课程 B2 末态续训（见 train.md §30）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape1.yaml --total-steps 30000000 --resume runs/cube_grasp_z1_hand2/grip_b2/latest.pt --tag shape1c

# 手形塑形 v4 / shape2（30M -> 36M）：cover 只数侧向接触指尖、pose 乘 tip，系数 2.0，从 shape1c 末态续训（reviewer 第二轮 B1–B4；见 train.md §31）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape2.yaml --total-steps 36000000 --resume runs/cube_grasp_z1_hand2/shape1c/latest.pt --tag shape2

# 域随机化 robust1（36M -> 50M，绝对预算）：方块位置/尺寸/质量/初始 yaw；full DR success .50 -> .75（见 train.md §32）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape2.yaml configs/robust1.yaml --total-steps 50000000 --resume runs/cube_grasp_z1_hand2/shape2/latest.pt --tag robust1

# 评测 full DR（stage 3）；half=--stage 2，nominal=--stage 1；分轴配置在 .tmp/dr_axis/
python tests/eval_ckpt.py --ckpt runs/cube_grasp_z1_hand2/robust1/final.pt --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape2.yaml configs/robust1.yaml --episodes 40 --stage 3 --seed 12345 --axis full
python tests/eval_ckpt.py --ckpt runs/cube_grasp_z1_hand2/robust1/final.pt --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape2.yaml configs/robust1.yaml .tmp/dr_axis/mass_only.yaml --episodes 40 --stage 3 --seed 12345 --axis mass_only
```

产物都在 `runs/<run.name>/<tag>/`：`progress.csv`（每迭代一行，含 8 项奖励分解）、`episodes.jsonl`、
`config_snapshot.json`（合并后的完整配置，单源可回溯）、`ckpt_XXXk.pt` / `latest.pt`。

## 多物体抓取任务（2026-12-08）

在 `cube_grasp` 之上新增 `@register("object_grasp")`：同一 26 自由度、同一观测/动作/奖励/PPO，只换物体几何。
支持 cube / banana / blanket / apple / bottle，物体表在 `scripts/build_model.py` 的 `OBJECTS`；
`capsule` 的 `size` 是 **[半长, 半径]**（香蕉全长约 23 cm、水瓶 18 cm），不是总长。

```bash
python scripts/build_model.py --object all      # arm_hand.xml + arm_hand_<obj>.xml（cube 保持旧文件逐位一致）
# 训练必须五文件链 + 独立 tag（四物体共享 out_dir，否则会互相续写）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape2.yaml configs/robust1.yaml configs/object_banana.yaml --tag l5_banana --num-envs 16 --total-steps 8000000
# 续训：加 --resume runs/object_grasp_z1_hand2/l5_<obj>/latest.pt --total-steps <绝对预算>
# 评测：同五文件链，--stage 1/2/3，--episodes 40 --seed 12345 --axis full
```

| 物体（几何） | robust1 先验 stage3 | 2M stage1 | 6M stage2 | 8M stage3 | strict 最好点 |
|---|---|---|---|---|---|
| 香蕉（胶囊 L .09 r .026，120 g） | everLift .150 / succ .175 | .950 / 1.000，hold .009 | .925 / 1.000，hold .056 | .650 / .875，hold .054 | 6M：20/40=.50 |
| 苹果（椭球 .035/.035/.032，120 g） | .425 / .775 | .625 / .800，hold .032 | .725 / .775，hold .066 | — | 6M：19/40=.475 |
| 水瓶（胶囊 L .06 r .03，200 g） | .125 / .075 | 0 / 0（40 eps 全无位移） | 停 | — | 0 |
| 被子（盒 .09/.065/.012，150 g） | 0 / 0 | 0 / 0（40 eps 全无位移） | 停 | — | 0 |

`strict = lift==1 且 holdEnd>=0.05`；`success` 仍是 `max_h>0.02`，对香蕉/被子过松，两者必须并列报。

结论（2026-12-08）：几何替换链路可用，香蕉 6M 出现真实指尖夹持（视频 19 帧手持无分离、hold .121）；
但 8M 的 stage3 只训练 1.6M，策略从"末端捏+铰链慢转"退化为"末端捏+抛掷"，everLift 与 hold 双降，
而 `success` 仍 .875 —— 峰值高度奖励被套利。水瓶/被子在 stage1 就学不会（薄片/大直径需要边缘捏取或包络，
非加预算能解决）。下一步优先改奖励与判据（r_airborne 加接触门、r_maxHight 改持续积分、success_strict 主闸），
细节与逐回合证据见 [train.md](train.md) §33、[experience.md](experience.md)。

## 评测与观察

```bash
python tests/eval_ckpt.py --ckpt runs/cube_grasp_z1_hand2/repro_8m/latest.pt --episodes 8   # 确定性策略
python tests/eval_ckpt.py --ckpt ... --stochastic                                           # 采样策略
python scripts/record_video.py --ckpt ... --out runs/videos/x.mp4 --stride 3                 # 出片（25fps）
# eval/record 的 --config 可省略：省略时自动读 ckpt 同目录的 config_snapshot.json
python scripts/monitor.py --csv runs/cube_grasp_z1_hand2/repro_8m/progress.csv               # A1–A12 规则
python scripts/slope_report.py --csv ...                                                     # first/mid/last 均值
```

## 规格对照（要点）

| 项 | 取值 |
|---|---|
| 观测 actor | 112 = q26 \| q̇26 \| 5 指尖15 \| 方块 pos3 + quat4 \| 上一步动作26 \| 5 指接触5 \| 腕 pos3 + quat4 |
| 观测 critic | 122 = 上面 + 在 74:84 插入 [方块线速度3, 角速度3, 四元数4(去符号)] |
| 动作 | target = q + 0.01·a → clip 关节限位 → EMA(0.5) → frame_skip=10 步内从实测 q 线性插值到目标；`configs/handa.yaml` 覆盖手部 20 维为 `hand_ref + 0.7·a`（绝对目标，见 doc/design.md §3.1） |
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

## 新任务：cube_spin（无摄像机盲旋转方块，2026-12-08）

新增 `src/tasks/cube_spin/task.py`：在同一 Z1+Hand2 模型上把臂冻结在示范抓握位，只让 20 个手关节动作，
目标是在**不看方块**的条件下把 6 cm 方块绕指定轴连续旋转。观测里没有任何摄像机/深度/图像特征：

| 段 | 维度 | 内容 |
|---|---|---|
| actor（部署可用） | 82 | 26 q + 26 qd + 20 last_action + 5 contact_any + 5 指尖力/5 |
| critic 特权（仅训练） | 13 | 方块 pos(3) + quat(4) + linvel(3) + angvel(3) |

95 维观测 = 82 维 actor + 13 维特权；`ppo.priv_start/priv_end = 82/95`，actor 只吃前 82 维。
动作 20 维 = 手关节绝对目标偏移（`hand_ref + 0.4·clip(a)`，再 EMA 0.5，`frame_skip=10` / 50 Hz），臂 6 维不动。
reset 从 `archive/demo_bc/data/bc_demos50.npz` 的 5 个 hold 帧（1865/1867/1869/1871/1875）取臂位/手型，
±3° yaw、10 步 settle，再给 13 个屈曲关节 `squeeze_offset=0.15` 形成掌根+手指的稳定抓握。

### 奖励：逐项移植 WM-Craftnet

`configs/cube_spin.yaml` 默认值与上游 `rotation.yaml` / `compute_hand_reward_finger` 对齐，每控制步直接相加，
**不乘 step_coeff**，最后 clip ±20：

| 项 | 公式 | 默认系数 |
|---|---|---|
| spin | `spin_coef · 1[ncon≥2] · clip(20·Δθ_axis, -6.28, spin_max_rate)` | 1.0，max rate 2.0 |
| axis_dev | `-coef · offaxis²` | 0.001 |
| vel | `coef · ‖v_cube‖` | -0.1 |
| contact | `coef · min(ncon, 5)` | 0.0 |
| dist | `-coef · mean(clip((d_tip-0.025)/0.03, 0, 1)²)` | 0.1 |
| torque | `coef · Στ²`（手部执行器） | -0.003 |
| work | `coef · Σ\|τ\|·\|q̇\|` | -0.003 |
| action | `coef · Σa²` | -0.002 |
| control | `coef · ‖target_hand - q_hand‖` | -1.0 |
| hand_pose | `coef · exp(-‖q_hand - q_ref‖²)` | 1.5 |
| obj_pos | `-coef · ‖p_cube - p_init‖²` | 100.0 |
| finger_force | `-coef · (exp(alpha·mean(relu(f-2N))) - 1)` | 0.9，alpha 0.01 |
| palm | `-coef · n_palm` | 0.0 |

`Δθ_axis` 是相对上一控制步的方块旋转沿指定世界轴的分量（`spin_reward_utils.py` 的 `compute_spin_deltas_from_rot_mats`），
乘 20 后再按 `reward_max_spin_rate=2.0` 截断；绕轴 90° 的 along 为 31.4159，off-axis 为 0。

与上游的**刻意差异**（都写在配置注释里）：

1. `spin_min_contacts=2`：只有方块仍有 ≥2 个接触体才给 spin。上游没有这个门，直接照搬会让策略学会
   “把方块甩出去，在空中自旋刷分”（pilot 前已用 36 组动作扫描证实甩出后 yaw 可以虚高）。
2. `hand_pose` 的参考不是默认张开手型，而是 reset settle 后的抓握姿态 `q_ref`；本任务从“已经抓住”开始，
   用上游的默认手型会把 1.5 的奖励变成常数偏置。
3. 训练 overlay `configs/cube_spin_train.yaml` 把 `no_spin` 终止放宽到 1000 步（> episode 500），
   因为 base 的 0.5 rad/s × 60 步会让“稳定持握但暂时不转”的回合在 1.2 s 被 -50 判死，PPO 无法学握持。

### 命令与门禁

```bash
python tests/smoke_spin.py                                  # 参考配置：会按 no_spin 60 步终止，验证终止逻辑
python tests/smoke_spin.py configs/cube_spin_train.yaml      # 训练配置：500 步不因 no_spin 终止
python tests/reward_probe_spin.py                           # spin 几何/逐项手算/接触门/特权切分
python -m src.train.train_ppo --config configs/cube_spin.yaml configs/cube_spin_train.yaml \
  --num-envs 8 --total-steps 500000 --tag spin_pilot
```

L0 实测：obs 95 / act 20 / dt 0.02；零动作 60 步漂移 0.0104 m、cube_z 0.0748、`r=+0.065`（overlay），
随机动作 200 步 0.89 ms/step、臂最大偏移 0.0087 rad。`reward_probe_spin.py` 的 spin 90°、5°、
接触门、actor/critic 切分与逐项手算全部 PASS。

2026-12-08 端到端 20k（4 envs，tag `e2e20k`，24.4 s）：4 iter 正常完成，末行 ret −71.81、len 400.2、drop .800、spin_deg 8.25°、spin_succ 0；只证明训练链路可跑，不证明旋转能力。

### 3.5 cm 方块 tripod 实验分支（2026-12-08）

`src/tasks/cube_spin/tripod_task.py`（registry `cube_spin_tripod`，配置 `configs/cube_spin_tripod.yaml`）
把方块缩到 3.5 cm（half 0.0175 m、质量按同密度 9.9248 g），用目标式 IK 的拇指/食指/中指 tripod 手型 reset；
`squeeze_offset=0.2` 持续挤压，`spin_axis_mode=object_x` 把旋转轴取为拇指-食指连线（reset 时方块本体系 x），
奖励仍逐项继承 WM 默认。

实测（`tests/reward_probe_tripod.py` / `tests/smoke_spin.py configs/cube_spin_tripod.yaml`）：

- reset 后 palm 接触 0、ncon 14、五指尖力合计 6.0 N；零动作 60 步漂移 0.0057 m、cube_z 0.0856；
- 500 步零动作到 trunc（no_spin 1000 未触发），漂移 0.0049 m、z 0.0857；
- 开环正弦步态（thumb/index/abd/all_curl 等，A .35、周期 50、250 步）净 spin 5.1–7.5°，与零动作基线 6.6° 同级，**没有产生净旋转**；
- 10k PPO（4 envs，tag `tripod10k`）19.2 s：len 500、drop 0、ret +404、spin_deg 6.7–6.9°；策略学会稳定持握，没学会旋转。

```bash
python tests/reward_probe_tripod.py
python tests/smoke_spin.py configs/cube_spin_tripod.yaml
python -m src.train.train_ppo --config configs/cube_spin.yaml configs/cube_spin_tripod.yaml \
  --num-envs 4 --total-steps 10000 --tag tripod10k
```

### 手心向上 palm-up 分支（2026-12-08）

目标是修正“掌心朝下、掌根压住方块”的物理瓶颈：新建 `model/scene/arm_hand_palmup.xml`，手 mount 绕世界 x
翻 180°（`--hand-mount-quat "0.5 0.5 -0.5 -0.5"`），掌心法线从 -z 变成 +z，手指仍朝 +x；方块放在掌心
（`--object-pos "0.56 0 0.238"`），由五指从上方/侧面围住，而不是掌根从上方压住。

任务 `src/tasks/cube_spin/palmup_task.py`（registry `cube_spin_palmup`）只覆写 reset：模型 keyframe 的
home 臂位 + 手型，13 个屈曲关节加 `hand_flex_offset=0.45`，方块 yaw ±5°、位置 ±2 mm，settle 600 步后
记录实际的 `_p0/_R0/_pose_ref`。奖励、95 维观测、20 维动作、82/95 特权切分全部继承 `cube_spin`。

实测：

- L0 `python tests/smoke_spin.py configs/cube_spin_palmup.yaml`：obs 95 / act 20，reset
  cube≈[0.534, 0.013, 0.225]，五指 `contact_any` 全 1，ncon 21，零动作 60 步漂移 0.002 m，PASS。
- L2 `python tests/reward_probe_palmup.py`：palm 接触 2、ncon 14、5 指接触；零动作 500 步到 trunc，
  未掉落，漂移 0.0199 m、z 0.2227、spin −3.18°。
- 开环正弦步态：零动作 500 步 spin 3.65°；大幅步态能瞬时转 20–37°，但全部在 76–404 步 cube_slip。
  这再次说明“掌心托住”不等于“能持续旋转”，可旋转性仍未解决。
- 100k PPO（8 envs，tag palmup100k）：12 iter、157.0 s；训练随机动作 drop .92–1.00、spin 12–14°；
  确定性 best/final 500 步都活到 trunc，ret −144.9/−142.5、spin 2.22°/2.29°、z .2229/.2227、ncon 11、palm 4。
  策略只学会稳定持握，没有净旋转。

```bash
python scripts/build_model.py --object cube --out model/scene/arm_hand_palmup.xml \
  --hand-mount-quat "0.5 0.5 -0.5 -0.5" --object-pos "0.56 0 0.238"
python tests/reward_probe_palmup.py
python tests/smoke_spin.py configs/cube_spin_palmup.yaml
python -m src.train.train_ppo --config configs/cube_spin.yaml configs/cube_spin_palmup.yaml \
  --num-envs 8 --total-steps 100000 --tag palmup100k
```

### 当前策略的旋转状态视频（2026-12-08）

```bash
python scripts/record_spin_video.py --max-steps 500
```

输出 `runs/videos/cube_spin_status.mp4`（1120×470、25 fps、11.2 s）、同名 `.json` sidecar 与
`runs/videos/cube_spin_status_frames/` 抽帧。左面板 `cube_spin` 6 cm（`e2e20k/final.pt`，20480 步），
右面板 `cube_spin_tripod` 3.5 cm（`tripod10k/final.pt`，12288 步）；均为确定性 mean action，
seed 12345/12346。实测：6 cm 回合 spin −3.17°（max 3.35°）、z 0.069、palm 2、ret +0.69；
tripod spin +6.65°（max 7.43°）、z 0.086、palm 0、ret +404.5。两者都活到 500 步，**都没有净旋转**。

### 试验结果（2026-12-08）

| 批次 | 预算/实际 | 关键改动 | 末段指标 | 判定 |
|---|---|---|---|---|
| pilot1 | 200k / ~90k | WM 默认 + contact 门 | len 450–477，drop .5–.9，spin 2–6°，ret −60…−76 | 停：r_spin≈0，control/dist 主导 |
| pilot2 | 300k / 160k | spin 5、control −0.01、vel −0.05 | spin 18.6°，drop .824，len 272，ret −31 | 停：提前掉落比持握更划算 |
| pilot3 | 300k / 60k | 失败罚 −100、动作/力矩罚缩小 | spin 2–15°，drop .5–.9，ret −60…−82 | 停：仍不学握持 |
| pilot4 | 500k / 140k | contact 0.02 + spin 10 + 失败 −100 | drop 1.0，spin 2–4°，ret −95 | 停：探索崩溃 |

pilot2 的算术是根因：稳定持握每步约 −0.08（control/dist/obj_pos/vel 合计），500 步约 −40；
转 15° 的 spin 奖励约 26，而提前失败只付 −20 且随后 reset 重新拿 spin 机会——**“转一点就掉”回报更高**。
pilot3/4 把失败罚提到 −100 后，策略反而更快掉（drop→1.0），说明当前掌根 power grasp 下 PPO 从零探索不出
“既保持接触又产生相对转动”的动作序列。

### 物理诊断与 limitation

- **掌根抓握绕 z 被掌面摩擦锁死**：36 组手指步态（opposed/pinky × offset/scale/amp）里 yaw>30° 的组合全部滑落；
  只有 offset .15/.2 + scale .2 + opposed amp .7 能活 250 步，但 yaw 仅 −0.4°/0.0°。低摩擦掌面（0.3–0.9）在 500 步内也掉，
  1.0 以上才稳定，不能靠“让掌心滑”解决。
- **手不够大，6 cm 方块无法对捏**：20 个手关节的差分进化最大拇指-食指间距仅 0.047 m（无约束网格 0.057 m），
  且 z 差 3.2 cm；当前手型是 power grasp，指尖都朝下卷。
- **3.5 cm 方块 + tripod 指尖抓握已实现为实验分支**：目标式 IK（拇指/食指/中指到三个面）残差 1.4/2.2/16.6 mm；
  用 s=0 快照 + `squeeze_offset=0.2` 持续挤压后，零动作 500 步漂移 0.0049 m、z 0.0857、palm 0，不再下滑；
  但开环步态与强制 IK 仍无净旋转，10k PPO 只学会持握。**稳定 reset ≠ 可旋转**，这是当前最现实的平台。
- **结论**：任务、观测/动作接口、WM 奖励、接触门、L0/L2 门禁与训练链路都可用；
  **“连续盲旋转”能力尚未学会**。不要把 pilot 的 spin 曲线当作能力证据——所有 pilot 的 drop 都在 .5–1.0。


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

# noup2side3：在 noup2side 之上把侧向判定从 |n_z|/|n| < 0.6 收紧到 0.2（只认水平侧向接触）
# 证据：0.6 会把"压方块上棱"的斜向接触（法线带 +0.4~+0.6 z）也算侧向，grip 涨到 0.49 却抬不动（doc/batch_plan.md §14）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2side3.yaml --total-steps 20000000 --tag noup2side3
# noup2side4：上面 + 姿态项只算手掌轴倾角（task.goal.yaw_free），放开绕世界 z 的 yaw —— 让手能转到"手指分列方块两侧"
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2side4.yaml --total-steps 20000000 --tag noup2side4
# noup2side5：上面 + 完全放开腕部姿态罚（task.goal.quat_free）——保持 v1 手部安装，让腕自己把四指转向方块侧面
#   （.tmp/probe_orn.py：v1 模型下绕 y±90°/z±90° 的腕姿态 6D IK 残差 0.0000，见 doc/batch_plan.md §17）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2side5.yaml --total-steps 20000000 --tag noup2side5
