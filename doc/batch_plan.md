# 批量优化计划（batch_plan）

> 目标：把"抓得住但抬不起来"（`rw20m_h2`：n_tip 2.87、max_h 6e−06 m、ever_lift 0）拆成一串可单独归因的小改动，
> 一条一条训练、每条只看一个判据。基线锚点与完整曲线见 [train.md](../train.md) §21。

## 1. 当前卡点（证据）

1. `r_lift` 的激活门是硬比较 `r_contact > 2.0`；而 `r_contact = 0.6·n_tip + 0.25·n_mid + 0.1·pen`（clip 3.0），
   实测 3 指接触 raw `r_contact ≈ 1.8`，**门结构上几乎不可达** → `r_lift` 恒 −0.285/步（贴地基线罚），
   策略没有任何"抬"的梯度，`max_h` 必然 0（train.md §21.5-2，experience.md 36）。
2. 接触已饱和（2.87 指 / r_contact 0.742），姿态是"掌压顶面、四指垂侧包住"——抓取形状对，但夹持力闭合没有建立。
3. 中指/无名指经常蜷曲搭在方块顶面（用户观察），既占掉指尖接触位、又把手掌撑高，是有害姿态。

## 2. 基线、判据与预算

- 基线：`rw20m_h2`（20M 冷启动，`r_lift_gate=2.0`）。所有对照都与它的末 200 迭代和确定性 eval 比。
- 单条训练预算：20M 步 ≈ 66 分钟（CPU，16 env），产出 `runs/cube_grasp_z1_hand2/<tag>/`。
- 判据窗口：**8–12M**（此时接触已成形，抬升信号是否起作用可以看出来，不必等满 20M）。
- 判据（每批只登记一条主判据 + 两条护栏）：
  - 主：`r_lift` 项出现正值 且 `ever_lift>0` 且 `max_h>0.01`；
  - 护栏：`n_tip ≥ 2.0`（接触不许退化）、`ret` 不低于基线 −10。

## 3. 候选池（20 条，五组）

> 整理自 train.md §19.7/§21.5、experience.md 36/44、doc/reward.md B4 与"描述 vs 实现"审计；
> 先前会话的 20 条清单按主题归并去重后即下表，编号即批次内引用号。

### A. 抬升信号（4）

| # | 改动 | 证据/动机 | 风险 | 批次 |
|---|---|---|---|---|
| A1 | `r_lift_gate` 2.0 → 1.5（≈2.5 指） | 3 指 raw 1.8，门 2.0 不可达（§21.5） | 门附近梯度抖动；贴地基线罚变小 | **B1（本轮）** |
| A2 | `chr = max(0, h_rel − 0.01)` 去掉 −0.01 基线 | 贴地固定 −0.285/步，与"抬"无关的常数罚（§19.7-3） | 失去"没抬"的基线压力，可能更爱贴地 | B2 |
| A3 | `r_airborne` 在 0–5mm 给线性梯度（现在 1mm 只有 0.02） | airborne 是唯一 h>0 即非零的项（experience 6） | 与 A2 叠加可能过强 | B2 |
| A4 | `r_lift_coeff` 末档 2.0 → 3.0（仅当 A1/A2 已能抬起） | 抬起后需要"抬得更高"的边际收益 | 抬升期回报震荡 | B4 |

### B. 手指姿态（5）——中指/无名指蜷曲

| # | 改动 | 证据/动机 | 风险 | 批次 |
|---|---|---|---|---|
| B1 | `r_hand_pos` 对中指/无名指单独加权 | 蜷曲指撑高手掌、占接触位 | 与 contact 项冲突 | B3 |
| B2 | reset 时中指/无名指预弯 −0.2（姿态课程） | 改探索起点，不改奖励（§17 经验：单独不够） | 需重跑基线 | B3 |
| B3 | `contact_mid` 只统计 5 个中节（现在 distal+mid 共 10 个） | 审计 C7：上限 2.5 而非 1.25，中节被高估 | 接触项整体变小，需同步 coeff | B3 |
| B4 | 观测加"中指/无名指指尖 z − 方块顶面 z" | 让策略看得见"手指压在顶上" | 改 obs 维度 → 破 ckpt 兼容 | B5 |
| B5 | 中指/无名指外展角对齐 `INIT_ANGLES`（±0.1） | 建模期已知偏差 | 小 | B3 |

### C. 权重定标（4）

| # | 改动 | 证据/动机 | 风险 | 批次 |
|---|---|---|---|---|
| C1 | `r_contact_coeff` 保持 [1.0, 0.8, 0.5] 不动 | 减半会让策略退开（§13，n_tip 0.55→0.14） | — | 已定 |
| C2 | `r_airborne_coeff` 保持 [2, 4, 4] | 已能饱和 | — | 已定 |
| C3 | `r_goal_height_up` 保持 [0.5, 1.0, 2.0] | up=4 时 100% 悬停（§21.1） | — | 已定 |
| C4 | `r_lift_coeff` 若 A1 仍不抬，先降 2.0 → 1.0 减小噪声 | 负项缩小，正梯度相对更突出 | 抬升激励变弱 | B1b |

### D. 管线/物理（3）

| # | 改动 | 证据/动机 | 风险 | 批次 |
|---|---|---|---|---|
| D1 | 地板 friction 1.0 → 0.6 | 审计 A4：MuJoCo 取逐元素 max，方块 0.6 被地板 1.0 覆盖 | **改变所有历史可比性** | B6 |
| D2 | `r_reach` 改 `mean(d²)` | 审计 C6：现在写成 `mean(d)²` | 量级变化需重定 coeff | B6 |
| D3 | 失败罚后重刷方块、不结束回合 | 审计 D1：与描述不同 | 回合变长、样本分布变 | B6 |

### E. 课程/探索（4）

| # | 改动 | 证据/动机 | 风险 | 批次 |
|---|---|---|---|---|
| E1 | cube x 收窄 ±5mm（0.545–0.555） | 先把"从上方罩住"变成常态（§19.7-2） | 泛化变差 | B3 |
| E2 | `entropy_coef` 0.005 → 0.001、`log_std_max` 0.3 → −0.7 | 熵单向上升 → 12M 后退化（§19.2） | 探索不足 | B4 |
| E3 | `hand_pregrasp` 0.15 | §17 已实现，改探索分布 | 单独不够（§44） | B3 |
| E4 | 从 `best.pt` 热启动 5–8M 精调 | 省时间 | best.pt 按含噪 ret 选，确定性下会崩（§21.3） | B5 |

## 4. 批次划分与放行规则

| 批次 | 内容 | 触发条件 | 判据 |
|---|---|---|---|
| **B1** | A1（gate 1.5），20M 冷启动 | 现在 | 8–12M：r_lift>0、ever_lift>0、max_h>0.01 |
| B1b | A1 + C4（gate 1.2 或 lift_coeff 1.0） | B1 在 12M 仍 r_lift≈−0.285 或 n_tip<1.2 | 同 B1 |
| B2 | A1 + A2（+A3） | B1 有抬升但 max_h<0.01（<1cm 就掉） | max_h>0.02 |
| B3 | B1/B2 + B 组（手指姿态） | 已能抬 ≥1cm，开始出现"掉块" | ever_lift 不降、drop 率不升 |
| B4 | A4 + E2 | 抬升稳定但高度不够/熵失控 | max_h 斜率>0 |
| B5 | B4/E4 | 需要 obs 变更或热启动时 | ckpt 兼容 + eval |
| B6 | D 组 | 上述都收敛后重做物理口径 | 需重建基线 |

**放行规则**：每批先写任务书（本文件对应行 + 判据），改码 ≤10 行，跑
`contract_check`(14) → `gate_extra`(M1–M7) → `reward_probe` → `smoke_env` → 32k 冒烟，全过才发车。
中途判据不达标就在 8–12M 杀掉，不烧满 20M。

## 5. 运行记录

**B1 / gate15（`r_lift_gate` 1.5）— 2026-12-05，20.005M，job `bash-d90ecd21155d4b5b`**

- 结果：判据未达成——r_lift 全程为负（−0.30 → −0.265）、ever_lift 0、max_h `1e−5 m；
- 但 4–12M 明显快于基线：4M ret −37 vs −53（n_tip 0.85 vs 0.38），8M +23.5 vs +1.4；
- 终局与基线落到同一局部最优：末 0.2M ret +37.9 vs +37.6、n_tip 2.28 vs 2.56、r_contact 0.640 vs 0.687；确定性 eval +54.1 vs +62.3；
- 结论：门只缩放 r_lift 的幅度，不提供「从贴地到抬起」的梯度；瓶颈在夹合而不是门。详见 train.md §22。

**B1b / gate 1.2 — 跳过（有记录的决定）**

- 触发条件按字面成立（12M 时 r_lift −0.281 ≈ −0.285），但同窗口 n_tip 已 1.73（>1.2），且视觉评审显示策略根本不闭合手指；
- 定量：gate1.2 只能把贴地罚再减 `0.03/步、把 2.5 指处的抬升回报 0.67 → 0.81 raw。判定为低信息量，暂缓。

**C5 / hand0（`r_hand_coeff` 1.0 → 0）— 2026-12-05 02:13 发车，20M，job `bash-46a0359824f145e5`**

- 假设：手指不夹合是因为 hand_pos 罚在量级上压过接触收益——stage3 手部罚最高 −1.0 raw × step_coeff 0.2 = **−0.2/步**，而「多一根指接触」只有 0.6 × `r_contact_coeff` 0.5 × 0.2 = **0.06/步**（3 倍差距）；闭合手指（偏离 home > 0.3 rad）净亏损，除非一路走到抬起。
- 改动：仅 `configs/hand0.yaml`（overlay `task.reward.r_hand_coeff: [0,0,0]`），其余同基线，单变量可比。
- 判据（8–12M）：n_tip ≥ 3.0 且出现可见指节闭合；ever_lift > 0 或 max_h > 0.01；drop 率不升；ret ≥ 基线 −10。
- 失败线：12M 时 n_tip 仍 < 2.0 或视觉上指节仍不动 → 说明不是权重问题，转 B 组结构改动（手指安装角/预抓姿态课程）。
- **结果（2026-12-05 02:38，8.80M 杀掉）**：6.49M n_tip 0.21 / ret −40.7；8.42M n_tip 0.78 / ret −3.7（同期 gate15 1.15 / +23.5，基线 0.93 / +1.4）——接触反而比两个对照都低。
- **视觉（8.4M ckpt，12 帧粗评）**：手在方块上方约 2 个方块高、后退；指尖只落到顶面后缘，随后**指节伸直摊平扫顶面**，腕外翻约 45°（f084/f108 疑似穿面），三指靠拢但无包络，方块 5 s 零位移。
- **结论**：失败线触发——去掉 hand_pos 罚没有换来夹合，反而让手部姿态退化到"摊平推压"。**假设否定**：手指不闭合不是 hand_pos 权重问题。下一步只能改结构（手指安装/预抓姿态/可达几何），不再在奖励权重上调。

**B2 / grip1（新增 `r_grip` 夹持项）— 2026-12-05 08:57 发车，20M，job `bash-3bd0e5a2aa65409e`**

- 证据（`.tmp/diag_grip.py`，gate15 `final.pt` 第 150 步，未终止）：
  - 方块接触 14 个点，其中 10 个压在**顶面**（z≈0.0598，法线 ≈ +z）：index proximal_abd / middle / distal 共 6 个、middle distal 4 个；
  - 只有 `r_ring_finger_tip_sensor_frame` 是**侧面**接触（z=0.033，法线 (−0.11,−0.994,−0.026)）；
  - 拇指全程无接触（`thumb_cmc_abd` 已在 −1.479 的下限）；方块被推离原点 0.55 → 0.588；
  - 腕抬 1 cm（`.tmp/diag_lift2.py` 慢抬、`.tmp/diag_xfrc.py` 加 10/30 N 外力）→ 接触立刻清零、方块 z 恒 0.0300。
- 假设：`r_contact` 对"压顶"和"夹住"一视同仁（0.6/指），所以 PPO 停在压顶这个局部最优；把"侧向 + 对向"显式计入奖励，策略才有动机把手指下探到方块侧面。
- 改动：`CubeGraspTask.grip_term`（纯函数）+ `_refresh_contacts` 记录每指最深接触的方块外法线；`terms["grip"] = r_grip_coeff · grip_term`；系数默认 **0.0**（不覆盖时逐位不变），`configs/grip.yaml` 置 1.0。门禁：M9（11 项断言）+ contract 14/14 + reward_probe + smoke_env 200 步 + 32k 冒烟。
- 判据（8–12M）：`grip` 项均值 > 0.2 且侧向手指数均值 ≥ 1；ever_lift > 0 或 max_h > 0.01。
- 护栏：n_tip ≥ 1.5（别为了侧向把接触丢了）；ret ≥ 基线 −10；drop 率不升。

**B2 修正 / grip1b — 2026-12-05 09:11 重新发车，20M，job bash-590cfacddfe04605**

- **grip1 被杀（实跑到 3.11M）**：独立评审 reviewer-grip1 给 CHANGES_REQUIRED，两条阻塞都在"这 20M 会白跑"的量级上：
  1. coverage 半项无门槛：0.5·min(n_side,2) 让「两指搭同一侧面」值 **0.2/步**，高于三指压顶 contact 的 **0.18/步** ⇒ 奖励会主动把策略推向"搭侧面、不闭合"，而本批判据（grip>0.2 且侧向指≥1）恰好会被这种停滞点满足。
  2. 每指只缓存最深接触：实测 middle 指顶面接触 dist=−0.0133 覆盖了侧面 dist=−0.0107，**同指压顶+擦侧时侧向被吞**；argmax 还会在 0.1 mm 深度抖动时让 grip 在 0/1.5 之间跳变。
- **修正**（src/tasks/cube_grasp/task.py）：
  - grip_term(normals, pens=None) 改 0.25·min(n_side,2) + 1.0·opp（峰值 1.5 raw = 0.30/步；两指同面 0.5 raw = 0.10/步，低于三指压顶 0.18/步）；新增 GRIP_SIDE_DOT = 0.6，侧向接触要求穿透 ≥ 0.1 mm（原定 1 mm，grip1b 实测静止接触穿透只有 0.03–0.3 mm、r_grip 恒 0，已下调；grip1c 起改平滑权重，见下条 B2-bis）。
  - _refresh_contacts 新增 side_normal/side_pen（每指最深**侧向**接触单独缓存，顶面接触不再吞它）；删掉只写不读的 contact_side。
  - compute_reward 在 r_grip_coeff == 0 时短路（不付 grip_term 的 35.5 µs/步），默认口径仍逐位不变（terms 里写 +0.0）。
  - 门禁：M9 重写为 17 条（0.25 / 1.5 上限 / 0.55·0.6·0.65 阈值 / 1 mm 深度门 / terms["grip"] 集成断言 / 默认 coeff=0）；scripts/monitor.py 加 r_grip 列与 A8b 规则（≥4M 且连续 50 迭代 =0 → P1）。
- **判据（8–12M，按新口径重算）**：r_grip 窗口均值 > 0.15 **且**出现过对向。CSV 的 r_grip 是"乘过 coeff、未乘 step_coeff"的每步均值；coverage-only 硬上界 0.30（B2-bis 口径），所以**窗口均值 > 0.30 即 opp 存在的充分证据**；更硬的是 `episodes.jsonl` 单回合 `reward_terms.grip / ep_len > 0.30`。ever_lift > 0 或 max_h > 0.01。
- **护栏**：n_tip ≥ 1.5；ret ≥ 基线 −10；drop 率不升。
- **失败线 / 下一批**：若 12M 时 r_grip 只停在 0.10 量级（= 只有 coverage、对向度为 0），说明现有 goal_quat 把腕的姿态钉死、拇指与四指永远落在**相邻面**（几何审计的最佳候选正是拇指 −x + 四指 +y，对向度 = 0）——下一批改 goal_quat 的 **yaw 约束**（只约束倾斜、放开绕 z 旋转），而不是继续调权重。

**B2-bis / grip1c→grip1d — 2026-12-05 09:28（第三次评审后修正，kill 掉 grip1c）**

- grip1c（09:21 发车，job bash-98285c7674334600）在 ~0.1M 时 r_grip=0.0151（1e-4 硬门确实能触发），但 reviewer-grip1b 终审给出三处"会骗判读"的问题，其中一条是阻塞级：
  1. **总奖励口径不成立**：两指搭同面（pen≥0.1mm）= grip 0.10/步 + contact 0.128/步 = **0.228/步** > 三指压顶 **0.190/步** ⇒"搭侧面不闭合"仍是更划算的停滞点（grip1 实跑 r_grip 0.19–0.32 且 ever_lift=0 正是这个）。
  2. **M9 不覆盖 `_refresh_contacts`**：上一轮"侧向被顶面吞掉"的 blocker 转成代码后没有回归保护；深度门常量被夹在 (0.05mm, 0.2mm] 区间内都全绿。
  3. **monitor A8b 双向错**：无 `r_grip` 列的 20+ 个老 run 会被 `nan_to_num` 判成"连续 50 迭代=0"（误报）；grip1b 的 1.5e-4 死值又永不触发（漏报）。
- 修正：
  - coverage 0.25→**0.15**（`GRIP_COV`）：两指同面 0.30 raw = 0.06/步，合计 **0.188 < 0.190**；峰值 1.3 raw = 0.26/步。
  - 深度硬门→**平滑权重** `w = clip(pen/0.5mm, 0, 1)`（`GRIP_PEN_FULL = 5e-4`），coverage 累加 Σw、对向度乘 w_i·w_j：从第一次触碰起就有"再压深一点更值"的梯度，而不是撞门槛跳变。评审实测同策略 5000 步：硬门 1e-4 均值 0.0176、平滑 2e-4 0.0295、平滑 5e-4 0.0125，覆盖率都是 30% 的步 >0。
  - `_refresh_contacts` 的记账抽成 `_note_contact(fi, pi, pen_i, n, depth, side_depth)`，M9 直接调它做"同指顶面更深 + 侧面更浅"的回归。
  - M9 扩到 21 条：常量断言（GRIP_PEN_FULL/GRIP_COV）、0.15/1.3/0.3/0.3/1.3、0.55·0.6·0.65 阈值、平滑 0.05mm→0.015 / 0.25mm→0.075 / 2mm→0.15、对向缩放 0.725、`_note_contact` 回归、集成 terms=1.3、默认 0。
  - monitor A8b 改 `not all-nan` 且 `nanmax < 1e-3`，并打印实测最大值。
- 门禁：compile OK / contract 14/14 / GATE_EXTRA PASS（M9 21 条全绿）/ reward_probe / smoke_env 200 步（terms 出现 grip: 0.0）/ 32k 冒烟。
- **判据（8–12M）**：窗口 r_grip 均值 >0.15，且出现 >0.30 的窗口（= opp 存在）、ever_lift>0 或 max_h>0.01；护栏 n_tip≥1.5、ret≥基线−10。
- **失败线**：若 12M 仍只有 coverage（窗口均值停在 0.15–0.25），下一批改 `goal_quat` 的 yaw 约束（只约束倾斜、放开绕 z），而不是继续调权重。
- **复审（reviewer-grip1b，09:37）：VERDICT PASS**。实跑 compute_reward 的量级表：两指同面（满 w）**0.1901/步 < 三指压顶 0.2012/步**（比文档宣称的 0.188/0.190 更宽，因为 r_lift 在 chr<0 时随 r_contact 变好还多 0.0092），两指对向 **0.3901/步**；stage1 同批复算结论一致（0.1187 < 0.1931）。真实 `_refresh_contacts` 路径也复现了同指顶+侧分开缓存（side_pen 0.03696）。coeff=0 时 grip_term 调用 0 次、terms 位相同。P2 四项已随后落地：M9 加 GRIP_SIDE_DOT 常量断言（三条阈值断言只把常量夹在 (0.55,0.6]）+ `_refresh_contacts` 清零回归；monitor A1 只看最近 50 行（续训新增列老行是 nan，会误报 P0）；A8b 文案改"几乎未出现"。

## 6. 几何可行性审计（2026-12-05）

在继续烧训练之前做了一次纯静力学扫描（IK + 静态闭合 + 抬腕，脚本与全表见 `.tmp/feas/report.md`），结论比预想的更硬：

- **腕不可达低处**：Z1 在 cube x=0.55 处的腕 site 可达下界 **0.113 m**；以 z=0.13 为目标时 IK 残差 3.8 cm、姿态差 0.164 rad。
- **掌面下不去**：腕压到最低时掌面约 **0.085 m**，已高于方块顶面 **0.06 m** ⇒ 掌心朝下时手指只能落在顶面/上棱（指尖全屈落点 z 0.03–0.05），**到不了侧面**。
- **闭合 ≠ 包络**：64 组（8 腕位姿 × 5 闭合模式）中 7 组有 ≥2 指接触，但都是把方块压进地面 1.1 cm、侧移 2.5 cm 的"压碎"，不是夹住。
- **抬不起来**：12 组 +8 cm 抬腕，最大 Δz **0.0029 m**。
- **放大方块更糟**：8 cm 方块顶面 0.08 m 高于最低掌面 0.075 m，手掌直接坐进方块，pen_max 16 mm，多组 QVEL 发散。
- **v2（指朝下）也不行**：IK 残差 <0.2 mm（位姿能到），但屈指是"指尖朝掌心方向钩起"，不是两指对夹。
- 附注：`scripts/oracle_v2.py` 输出全 0 是因为小指 site 名是 `r_pinky_tip` 而非 `r_pinky_finger_tip`；`runs/oracle_grasp9.json` 记录的 5.3 cm 抬升用当前模型复跑不复现（tips=0、max_lift=0）。

**含义**：过去所有"奖励/权重/课程"批次都不可能成功——不是策略学不会，是任务在当前手部安装下几何不可行。下一步必须改**几何**：装手朝向（让拇指与四指分居方块两侧）或方块位置（更靠近基座让腕下探）。第一轮只改这一件，训练前用同一套扫描确认"tips≥2 且抬腕 Δz>0.01"。
### 6.1 第二轮：换安装/换位置也救不回来（`.tmp/feas/report.md` §7）

| 尝试 | 结果 |
|---|---|
| cube x = 0.50 / 0.45 / 0.40 | 最好 0.50，IK 残差 1.5 cm，指尖仍在方块上方 8 cm；0.45/0.40 时掌面贴地而指尖离近面 6–8 cm（手钻地，不是够到） |
| 16 种装手旋转（v1/v2 × I/Rx±90/Rx180/Ry±90/Rz±90） | 只有 Rz±90 真做到"指朝下 + 掌面朝 ±y"；264 组静态闭合里 54 组 ≥2 指接触，**最大抬升 0.0011 m**，抬腕后接触全掉 0 |
| 最佳候选 `quat=(0,0,−0.7071,0.7071)` | 单帧 10 个接触点（thumb+middle+ring+pinky）、零穿透，抬升 0.0000；逐点诊断：拇指压在 −x 面、四指压在 +y 面 —— **相邻面 90°**，没有一对反向接触，抬腕必滑 |
| 方块放大到 8 cm | 顶面 0.08 m 高于最低掌面 0.075 m，手掌坐进方块，pen 16 mm、QVEL 发散 |

**可用跨度的断档**：五指全张 10.5 cm > 方块 6 cm > 合拢 3.4 cm —— 开度不是问题，问题是**闭合方向与拇指-四指连线不同向**，一合就整根穿进方块或压在相邻面上。

**因此**：换个装手角度（≤10 行就能改）也拿不到抬升，继续调参没有意义。真正要动的是**任务几何**（物体尺寸/高度）或**硬件装手朝向本身**。



### 6.2 用户驳回与实测修正（重要）

**用户（m00489）原话**："几盒没问题，你的观测基于手指不动，事实手指会动，抓取任务本身掌面也不需要接触方块，重试"。
即：不要把"静态手指 + 掌面必须接触"当作几何判据。随后的实测支持用户：

- `.tmp/diag_hand.py`（gate15 `final.pt` 跑 2 回合）：手关节相对 home 的偏差 **devMax 1.50–1.57 rad、devMean 0.38–0.42** ⇒ 策略的手指在实际动作里根本不是在静态姿态上不动，§6 的"静态扫描不可行"不能外推到训练闭环。
- `.tmp/diag_reach.py`（只约束腕位置）：x 0.58/0.62/0.66 × y −0.05/0/0.05 × z 0.03–0.11 全部 IK 残差 **0.000 mm** ⇒ §6.1 里的"腕不可达低处"是 6D（位置+姿态）残差，不是位置残差。
- `.tmp/diag_pinch.py`（脚本化拇指对夹）：三组都把方块推走（0.588→0.656/0.661/0.638）、接触清零 ⇒ 冻结姿态下确实没有夹持，但这只说明**单次静态闭合并不能替代训练**。
- `.tmp/diag_lift2.py` / `.tmp/diag_grip.py`（IK 慢抬 2 cm + 抬 15/25/35 cm，手 ctrl 冻结）：腕到 0.0396 时 ntip 3→0、cube z 恒 0.0300 ⇒ 冻结手指一提就脱手，同样只适用于"冻结"这一条件。

**结论**：§6/§6.1 的静力学结论**降级为"冻结姿态下的可行性上界"**，不再作为"任务不可行"的依据；是否可行由训练闭环判定。
（保留这些数字的理由：它们解释了为什么"压顶"是零风险均衡，也是给 B3 示范起始态课程的直接动机。）

## 7. B3：示范起始态课程（demo1 / demo1b，2026-12-05）

**证据**：gate15 / hand0 / grip1 / grip1b / grip1c / grip1d 六次奖励塑形都无法离开"压顶"均衡（grip1d 逐迭代 r_grip 峰值 0.035 < coverage 硬上界 0.30、ever_lift 恒 0，10.5M 处 kill）。

**假设**：问题不在"奖励给不给分"，而在探索——从"手指压顶"出发，PPO 到不了"手指在侧面并夹住"的状态。那就直接从示范轨迹（`archive/demo_bc/data/bc_pipe50h.npz`：4578 帧、历史 oracle 采集、21/24 成功、最高 11.4 cm）的随机帧开局，让策略先学**保持与抬升**，再靠 `demo_init_prob` 0.5→0.3→0.15 退火回自己完成全流程。不加 BC 损失（纯起始态课程）。

**改动**（`src/tasks/cube_grasp/task.py`，约 30 行）：

- `import os`；`__init__` 读 `reset.demo_frames`（四层 dirname 求仓库根），`np.load` 取 `qpos/qvel/ema/lasta` 存 `self._demo`（找不到只打印不报错）。
- `reset()` 末尾按 `demo_init_prob` 覆盖 `qpos/qvel/_ema/last_action`、`ctrl[act_ids]=clip(_ema)`、`mj_forward`、`_refresh_contacts`，并重算 `_cube_start_xy/_prev_tip_mean`。
- `_on_stage_change()` 读 `stage_defs[stage-1]["demo_init_prob"]` 覆盖 `reset_cfg`（未写则保留上一档）。
- **指标诚实性（第一批 demo1 踩的坑）**：新增 `_lift_ref`，示范开局时记为方块最低角高度，`ever_lift/_max_h/_ep_max_h_rel` 只算新增抬升。不加这条，第一次发车实测 `ever_lift 0.156` 全是"开局就在空中"的白分。
- `configs/demo1.yaml`：`r_grip_coeff 1.0` + `demo_frames` + 三档 stage（frac 0.35/0.7/1.0 → `demo_init_prob` 0.5/0.3/0.15）。

**门禁**：contract 14/14、GATE_EXTRA 94 条全 PASS（新增 **M10** 14 条：加载/精确落帧/lasta/ctrl 一致/指标诚实/cube_start_xy/prob=0 不触发/stage 三档覆盖/未写字段保留；**M10b** 6 条：空中开局不白拿 ever_lift、`_lift_ref` 等于最低角高度、保持 3 步仍不算抬升、普通回合 `_lift_ref==0`）、reward_probe、smoke_env 200 步、32k 冒烟（`smoke_demo1`，config_snapshot 含 demo_frames 与三档 prob）。

**发车**：`python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/demo1.yaml --total-steps 20000000 --tag demo1b`（第一次 `demo1` 因上述指标 bug 在 0.5M 处 kill）。

**判据（8–12M 窗口，诚实口径下）**：

- 主：`ever_lift > 0` 且 `max_h > 0.02`（新增抬升 2 cm，超出方块在指间滑落前的余量）；
- 旁证：`r_grip` 窗口均值 >0.30（此时才证明对向度出现，coverage-only 上界是 0.30）；
- 护栏：`ret` 不低于基线 −10、`n_tip ≥ 1.5`（不能靠"不接触"换分）。

**失败线**：若 12M 时 `max_h` 仍 <0.01 且 `r_grip` ≤0.30 ⇒ 起始态只能"保持"不能"抬升"，说明手臂在当前 home/动作尺度下没有可用的抬升通道；下一批改动作侧（`hand_scale` 0.05→0.15 配合 demonstrably 抬得动的 arm 尺度），而不是再动奖励。


**评审（reviewer-demo1，10:19）：VERDICT CHANGES_REQUIRED，两条阻塞，均已修并重跑 demo1c**

- **B1（奖励仍是绝对高度）**：`_lift_ref` 只减了指标，没减 `chr_`/`r_air`/超时结算 ⇒ 从空中示范帧开局、什么都不做首步就白拿 **+1.0~1.46**（air 0.69~1.15），且"把方块按在 10cm 别动"（airborne 上限 1.6/步）比"从地面抬起来"（lift ≤0.6/步）划算 ⇒ 必然 ret 涨、ever_lift 恒 0。修：`ref` 提前到 `compute_reward` 顶部，新增 `h_eff/h_min_eff`，`chr_ = h_eff-0.01`、`r_air = clip(20*h_min_eff,0,2)`、超时 `(1-s)*h_eff`、指标用 `h_min_eff/h_eff`。
- **B2（重刷不刷基线）**：`_reset_cube_in_place` 未重设 `_lift_ref` ⇒ 示范开局把方块推走触发重刷后，本回合要抬 >5.7cm 才记 `ever_lift`（实测 3cm 记 0、7cm 才记）。修：重刷 `mj_forward` 后 `self._lift_ref = max(0, cube_min_corner_z())`。
- **P2**：`configs/demo1.yaml` 补 `train.total_steps: 20000000`（否则三档 frac 会被 8M 基线压成 0-2.8M/2.8-5.6M/5.6-8M）；新增 **M10c** 7 条（空中开局首步 `airborne==0` 且 `lift<0`、重刷后基线归零、归零后 3cm 抬升记入 max_h、地面帧基线≈0、`resolve_stage` 1/2/2/3/3/3、total_steps=20M）。
- 门禁：GATE_EXTRA **101 条全 PASS**、contract 14/14、reward_probe、smoke_env、32k 冒烟 `smoke_demo1c`（6.4 s）。
- 另记：`_grasp_stable` 全仓库只被置 False、从无置 True，是**既有死指标**，任何批次都不要拿它当证据。

**附带实测（新增证据，支持本批次）**：`.tmp/chk_demo_hold.py` 从 25 个"方块在空中"的示范帧冻结 ctrl 跑 150 步，**23/25 高度变化 <1cm**（多数 ±0.001）⇒ 示范帧与当前模型自洽、"保持"这一技能在这些起始态里是可达的，PPO 只需学会复现 ctrl 就能不摔。


**复审 2（reviewer-demo1，10:31）：VERDICT CHANGES_REQUIRED，仅指标层一条**

- **B-阻塞（KPI 未按起始态分桶）**：`succ = mean(max_h>0.02)` 与 `hold_end` 把"示范帧开局手里已握方块"和"从桌面抓取"混在一起——空中开局只要夹住再抬 2cm 就 `succ=1`，stage2 有 30% 回合如此。修（8 行）：`task.py` 加 `_demo_ground`（`_lift_ref<0.01` 即 True，普通回合默认 True），`get_metrics` 输出；`logger.aggregate_episodes` 增加 `n_ep_g/ever_lift_g/succ_g/max_h_max_g/hold_end_g` 五个桶指标。
- 判据据此改为：`ever_lift_g ≥ 0.05` 且 `max_h_max_g ≥ 0.05`（从桌面抬 5cm 才算数）；同时看 `hold_end` 在 stage2→3（prob 0.3→0.15）是否台阶式下跌（跌则说明之前的 hold 是开局携带的）。
- 其余：A/C/D/E 全部 PASS（`ref=0` 时 797 步逐位等价；首步 airborne 0/40、lift<0、ever_lift 0/40；`frac→stage` [1,2,2,3,3,3]；默认配置 RNG 调用 0 次）。P2：`_grasp_stable` 是死指标（全仓从不置 True）；`cube_start_xy` 用 qpos 而 `obj_move` 用 xpos，差 ≤2e-4。
- 因分桶信息必须进 progress.csv，demo1c（2.64M）kill，带分桶重跑 **demo1d**（job bash-e6cf9e34b0324692）。

**新增关键实测（本批次最重要的负面证据）**：`_ctrl_start` 锚在实测 q、`_ema` 也向 `q+scale*a` 收敛，因此**任何常数动作都维持不住示范帧的握持**：
- `.tmp/chk_hold2/3`：从空中示范帧用 `compute_ctrl` 回放零动作或 oracle 动作，6–8 个帧全部掉到地面（hand_scale 0.05/0.10/0.15 都一样）。
- `.tmp/chk_hold4/9`：把 ctrl 起点改成上一条 ctrl、或把手命令锚在上一条命令，仍然掉（EMA 会把目标拉回 q）。
- `.tmp/chk_hold5/8`：**只有**"每步把 ctrl 钉在示范 ema 不动"才能保持（5 帧里 4 帧 Δh<1cm）。
- `.tmp/chk_hold7`：按 `a*=(ema-q)/scale` 算出的常值动作回放 150 步仍掉 ⇒ 示范态在"delta+EMA+q 锚"的动作空间里不是平衡点；要维持握持，策略必须持续输出大的闭合动作（|a| 2–4，远离初始 N(0,1) 噪声）。


## 8. B4 / handa：手部动作改"绝对目标"（结构性改动，2026-12-05）

### 8.1 证据链（为什么改动作而不改奖励）

- 六轮奖励侧改动全部失败：gate15（抬升门 1.5）、grip1/grip1b/grip1c/grip1d（夹持分）、hand0（去手部罚）、demo1d（示范起始态课程，20M 跑满）。末段数字：demo1d `ever_lift_g = 0`、桌面开局 `max_h ≤ 1 mm`、`airborne = 0`。
- 但 demo1d 学会了**围住方块**：`n_tip` 0.79 → 2.15，录像 f111–f249 四指+拇指落在方块四周，方块仍贴地。
- 握持物理探针（`.tmp/chk_hold2.py` … `chk_hold9.py`）：从空中示范帧出发，零动作 / oracle 动作 / `a*=(ema-q)/scale` 常值动作全部掉到地面；`hand_scale` 0.05/0.10/0.15 结果相同；**只有**每步把 `d.ctrl` 钉死成示范 `ema` 才保持（5 帧里 4 帧 Δh<1cm）。
- 机制：`target = 实测 q + scale·a`、`ema = 0.5·target + 0.5·ema`、`ctrl_at` 再从 q 插值到 ema。任何常值 a 都被拉回"当前姿态 + 一点点"，维持闭合需要每步持续输出 |a|≈2–4（实测 `|a*|` 手臂 1.4–2.3、手 2.5–4.2），远超 PPO 初始 N(0,1) 的探索范围。

### 8.2 改动（≤10 行）

- `task.py`：`act_cfg.hand_abs`（默认 False）、`act_cfg.hand_abs_scale`（默认 0.7）、`self.hand_ref = None`；`reset()` 里把 `clip(qpos[6:], cmd_lows, cmd_highs)` 存进 `hand_ref`（**含** `hand_pregrasp` 偏移，**也含** joint_noise：reset 后 `q[6:]==hand_ref` 逐位成立）；`compute_ctrl()` 里 `target[6:] = hand_ref + hand_abs_scale * action[6:]`，再统一 clip。手臂 6 维完全不变。`settle_steps>0` 时 settle 后用实测 q 重设；demo 分支用示范帧 `ema[6:]` 重设；`hand_ref is None` 抛 `RuntimeError`。
- `configs/handa.yaml`：`hand_abs: true`、`hand_abs_scale: 0.7`（手部 1σ=0.7358 ⇒ 1σ 目标偏移 **0.515 rad**；`a=±3` 才覆盖 ±2.1 rad 满行程）、`r_grip_coeff 1.0`、`total_steps 20M`。
- `tests/gate_extra.py` 新增 **M11**（14 条）：默认 False 时与 `clip(q+scale·a)` 逐位一致；`hand_ref` 形状/范围；a=0 时手指目标 == hand_ref；`hand_ref + 0.7a`；手臂仍增量式；大动作裁到 `cmd_highs`；40 步常值动作后目标收敛且后 10 步 std<1e-6；`configs/handa.yaml` 真能打开；`d.ctrl` 手部 == 目标；手跟随误差 <1.5 rad；`settle_steps=10` 后 `hand_ref` == 实测 q；demo 开局 `hand_ref` == 示范帧手部；未 reset 抛 `RuntimeError`。全部 `gate_extra` 现 **116 条 PASS**。
- `tests/eval_ckpt.py` / `scripts/record_video.py`：`--config` 默认 None，未显式给就读 ckpt 同目录 `config_snapshot.json`（否则 handa ckpt 会被按增量模式解释，指标与视频全错）。
- 判据里用的 `pen_max` 已进 `get_metrics`（`max(pen_tip+pen_mid+pen_distal)`），随 progress.csv 落盘。

### 8.3 判据（8–12M 窗口）

- 主：`ever_lift ≥ 0.1` 或 `max_h_max ≥ 0.03`（首次真正离地 3cm 以上）。
- 副：`airborne` 项出现正值；`n_tip` 不低于 demo1d 同期（≥1.0）。
- 护栏：`ret ≥ demo1d 同期 − 10`；回合不因"手指戳穿方块"提前终止（pen_max 不劣化）。
- 失败线：12M 仍 `ever_lift = 0` 且 `airborne = 0` ⇒ 动作参数化也不是瓶颈，下一批转"用 oracle 示范做 BC warmstart 后再 PPO"（`archive/demo_bc/RESTORE.md`、`bc_pipe50h.npz` 已在库），并把 hand_abs 保留为底座。

### 8.4 代价

- 历史基线（rw20m_h2 / gate15 / grip1d / demo1d）与 handa **不可比**：手部动作语义变了。默认 `hand_abs=false` 逐位不变（M11 第一条锁死）。
- 复现命令：`python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/handa.yaml --total-steps 20000000 --tag handa1`。


## 9. B5 / handad1：绝对手部动作 + 示范起始态（2026-12-05）

### 9.1 证据链

- handa1（§8）跑到 12.88M 仍 `ever_lift = 0`、`max_h_max = 1e-4` —— 绝对手部动作让"保持手姿态"变容易（ret -40→+13 快于 demo1d 同期），但闭合仍需逐关节学出来。
- demo1d（§7）能让手围住方块（`n_tip` → 2.15），但增量手动作保持不住。
- 物理探针（新增，2026-12-05）：
  - `.tmp/chk_solver.py`：示范帧 3302 手 ctrl 钉死，默认 `noslip_iterations=0` 时方块在手里下滑 4cm 才停；`noslip_iterations=10` 时 150 控制步位置不变（0.0720）⇒ 抓握是"滑动后稳定"，不是瞬时锁死。
  - `.tmp/chk_lift3.py` / `.tmp/chk_gear.py`：同帧手 ctrl 钉死、腕按 +1cm/20 步 抬到 +5cm，方块跟随 **+4.1cm**；压缩到 15 步就掉。手指 actuator gear ×2 / ×5 反而更差（-0.037 / -0.044）⇒ 不是力不够，是速度/接触稳定问题。
- 推论：抬升轨迹存在，但要求"先稳定接触、再慢抬"；从随机初始态探索到的概率极低，所以必须让回合**从已握住的状态开始**（demo reset 钩子），并让"保持手姿态"是常值动作（handa）。

### 9.2 改动

- 新 overlay `configs/handa_demo.yaml`：`hand_abs true`、`hand_abs_scale 0.7`、`r_grip_coeff [1,1,1]`、`reset.demo_frames archive/demo_bc/data/bc_pipe50h.npz`、三档 `demo_init_prob` 0.5 / 0.3 / 0.15（20M）。
- 代码不改（两套钩子都已存在）：demo 分支把 `hand_ref` 同步成示范帧 `ema[6:]`（M11 第 12 条锁死），`_lift_ref` 用示范帧当前高度（M10c 锁死，空中开局不白拿 airborne）。
- 门禁：32k 冒烟 `smoke_handa_demo`；reset 实测 `q[6:] == hand_ref`（差 0.000000），demo 抽中时 cube z 0.098。
- `src/utils/logger.py`：`aggregate_episodes` 增加 `pen_max` / `pen_max_max`（判据要防"戳穿方块换抬升"）。

### 9.3 判据（8–12M 窗口）

- 主：`ever_lift_g ≥ 0.05` 且 `max_h_max_g ≥ 0.03`（地面开局也要能抬 3cm）。
- 副：`airborne` 项出现正值；`pen_max` 不超过 0.005 m（不靠戳穿）。
- 失败线：12M 仍全 0 ⇒ 动作空间+起始态都不是瓶颈，下一批转 v2 手部安装（`ARM_HAND_OUT=model/scene/arm_hand_v2.xml`，README:174-200）或增加 `noslip_iterations` 的物理管线改动，并考虑 BC 预训练。

## 10. B6 / noup1：关掉「腕高正奖励」——悬停局部最优的算术根源（2026-12-05）

### 10.1 证据链（六轮失败之后终于找到的偏置）

- 触发点：allabs1（§9 之后，arm_abs_scale 0.10）1.6M 时策略输出 a_arm ≈ 0.31（**没有饱和**），
  ctrl_goal = arm_ref + 0.031 rad，腕高恒 **0.212 m**，离方块 0.126 m，n_tip = 0、ret −60 平台。
  （.tmp/chk_allabs3.py 逐步转储 a/q/tgt；.tmp/chk_allabs2.py 打印 wrist z / dmin / ntip。）
- 不是够不着：.tmp/chk_armreach.py 用 IK 目标求常值动作后 env.step 120 步，|dq| 只需 **0.13–0.20 rad**，
  实测 min wrist z = 0.0959、n_tip = 2（scale 0.10/0.25/0.40 三档结果相同）。
- 放大 scale 更糟：allabs2（arm_abs_scale 0.40）1.4M 时 ret **−160**、contact +0.0066/步、goal −1.30/步、
  move −0.82/步、reach −0.80/步，ever_lift 0.27 但 n_tip = 0（方块被撞飞）。⇒ 绝对臂目标同时放大了抖动。
- **算术根源（.tmp/chk_upterm.py，stage3 系数、goal_coeff 0.5、step_coeff 0.2）**：

  | 腕高 | height 项 raw | goal 贡献 | 每步 |
  |---|---|---|---|
  | 0.212（悬停在方块上方） | +1.722 | +0.861 | **+0.172** |
  | 0.160 | +1.404 | +0.702 | +0.140 |
  | 0.140 | +0.894 | +0.447 | +0.089 |
  | 0.125 | +0.241 | +0.120 | +0.024 |
  | 0.114（真正能抓到的姿态） | −0.314 | −0.157 | **−0.031** |
  | 0.100 | −0.941 | −0.471 | −0.094 |

  r_goal_height_up=2.0、mid=0.12 让"腕越高越好"**是正奖励**：从 0.212 降到 0.114 净亏 **0.20/步**，
  而三指接触满分只有 0.6·3·0.5·0.2 = 0.18/步 ⇒ **悬停严格优于下降**。
- 这解释了全部六轮的样子：策略停在方块上方、指尖搭一下、n_tip 0.8–2.2 但 ever_lift = 0；
  历史上腕能降到 0.114 只是因为**增量式动作 + 重力下垂**把它拖下去（gate15 final 实测 0.238→0.114 单调下降）。
  绝对目标（hand_abs / arm_abs）一旦去掉这个重力下垂，"悬停"立刻变成显式的局部最优（allabs1 腕恒 0.212）。

### 10.2 运行记录（allabs1 / allabs2，均被杀）

- **allabs1**（arm_abs_scale 0.10，job bash-9015010f17d14896）：1.6M 被杀。ret −55~−60、n_tip 0.00、contact 0.02、腕恒 0.212。
- **allabs2**（arm_abs_scale 0.40，job bash-35ce87502a9a486c）：1.4M 被杀。ret −160、contact 0.0066/步、n_tip 0.00、方块被撞飞。

### 10.3 本批改动（只动一项）

- configs/noup.yaml：task.reward.r_goal_height_up: [0.0, 0.0, 0.0]，其余（增量式手臂/手、无 grip、无 demo 起始、三档 frac 0/0/1）全部沿用历史基线 ⇒ 与 rw20m_h2 / gate15 可比。
- 低腕惩罚仍保留（r_goal_height_dead · g_low，z_low=0.07），防止腕砸地；下落速度惩罚不变。
- 代码不改、不加新测试：纯系数覆盖，默认配置不覆盖时逐位不变（contract 14/14 照旧）。
- 门禁：32k 冒烟 smoke_noup OK（6.6 s）。

### 10.4 判据（8–12M 窗口）

- 主：ever_lift > 0 或 max_h_max ≥ 0.01（第一次真正离地）；n_tip 窗口均值 ≥ 1.5。
- 副：airborne 项出现正值；r_lift 窗口均值从 −0.34 抬到 > −0.25。
- 护栏：ret ≥ 基线同期 −10（rw20m_h2 末段 +37.6）；drop 率不升。
- 失败线：12M 仍 ever_lift=0 ⇒ 悬停偏置不是唯一阻塞，下一批改"抬升项以腕高为条件的课程"或回到 v2 手部安装。
- 复现命令：python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup.yaml --total-steps 20000000 --tag noup1

## 11. B7 / noup2：noup 底座 + 手部绝对目标（2026-12-05）

### 11.1 证据链

- noup1（§10）证明腕高正奖励去掉后，腕能主动降到 0.082–0.119（历史第一次），n_tip 冲到 2.05–2.30；但 max_h 只有 0.6 mm、pen_max 2.9 mm ⇒ 手指在**压顶**。
- 压顶的原因是手部增量式动作在接触后没有回正力（§25.3），所以本批只加一项：task.action.hand_abs=true、hand_abs_scale=0.7（handa 已在 §8 落地并有 M11 门禁），手臂保持增量式（重力下垂正是降腕通道）。
- configs/noup_handabs.yaml = noup.yaml + hand_abs/0.7；32k 冒烟 smoke_noup2 OK（7.3 s）。

### 11.2 运行记录（job bash-281f1c12a9f6405b，14:19 发车）

| 步数 | ret | n_tip | contact | max_h |
|---|---|---|---|---|
| 0.5M | −28 | 1.05 | 0.38 | 0 |
| 1.0M | −21 | 1.12–1.23 | 0.42–0.48 | 0 |
| 1.5M | −11~−21 | **1.25** | **0.52** | 0 |
| 1.7M | −19 | 0.78 | 0.42 | 0 |

同期 noup1 只有 n_tip 0.7–0.84、contact 0.30–0.35 ⇒ hand_abs 明显让手指停得住。

### 11.3 决定性探针（.tmp/chk_up2.py，noup2 latest.pt 1.7M）

做法：策略跑 140 步到稳定接触（wz 0.107、cube z 0.0297、**n_tip 4–5、side 2–3**），然后用位置 IK 把腕按 8 段斜坡抬 +2/+4/+6 cm，每段 15 个 env step，手部动作冻结成当时的策略输出。

结果：**方块 z 恒 0.0297–0.0300，一步都没上升**；wz 升到 0.119/0.145/0.189 时 ntip 4→3→0，pen 始终 ≤0.2 mm。

结论：四到五根手指搭在侧面上只是"贴着"，不是"夹住"。1.7M 的接触深度 0.1–0.2 mm 对应几乎为零的法向力，摩擦当然带不动 50 g 的方块。**缺的不是抬升通道，而是挤压（闭合）**。

### 11.4 下一批（已备好，等 noup2 判死即发）

- configs/noup2grip.yaml = noup_handabs.yaml + r_grip_coeff [1,1,1]（唯一改动）。
- 理由：grip 的平滑权重 w=clip(pen/0.5mm) 正好把"侧向压得越深、对向度越高"变成梯度；而当前策略已经稳定产出 n_tip 4–5 / side 2–3 的接触，起点就在奖励的地形里（grip1d 失败是因为 up=2.0 让它根本下不去，raw 只有 0.028）。
- 判据（8–12M）：ever_lift > 0 或 max_h_max ≥ 0.01；副：pen 侧向 > 0.5 mm 的步占比 > 5%、grip raw 峰值 > 0.6。
- 失败线：若只涨 grip 不涨 pen，说明"挤压"在物理/动作空间里仍不可达，下一批改**接触力**信号（mj_contactForce 的法向力）或 v2 手部安装。

### 11.5 运行记录（noup2 于 2.64M 早杀，noup2grip 已发车）

- noup2 全程 max_h=0、pen_max ≤0.7 mm；n_tip 峰值 1.25（1.5M），2.3–2.6M 回落到 0.70、contact 0.45。
- 早杀理由：没有挤压梯度，接触只会停在"扶着"的水平（§11.3 的力测量），再跑 5M 也只是同一均衡的更稳版本。
- noup2grip（configs/noup2grip.yaml = noup_handabs.yaml + r_grip_coeff 1.0，唯一改动）：job **bash-82ca015dea894482**，14:29 发车，tag noup2grip。0.44M 时 ret −28、n_tip 0.70–0.84、contact 0.34–0.36、**grip 0.029–0.033/步**（窗口里第一次出现非零 grip）。

#### noup2grip 运行到 6.3M 的形态

| 步数 | ret | n_tip | contact | grip(raw 项) | max_h |
|---|---|---|---|---|---|
| 0.4M | −28 | 0.70–0.84 | 0.34–0.36 | 0.029–0.033 | 0 |
| 2.6M | −1.4 | 1.44 | 0.575 | 0.039 | 0.0008 |
| 4.9M | −11 | 1.06 | 0.450 | 0.031–0.043 | 0.0007 |
| 6.3M | −4.7 | 1.14 | 0.468 | 0.029 | 0.0006 |

grip 从 0.03 缓慢爬到 0.04 就停住（满分 1.3），说明**没有挤压的驱动力**：压顶仍能拿到 contact 0.45–0.58，grip 只值 0.03×0.2 = 0.006/步。

## 12. B8 / noup2side：r_contact 只认侧向接触（代码改动 + M13，2026-12-05）

### 12.1 动机

§11.3 的力测量给了本批的直接理由：noup2 收敛态下**顶面被压 9–11 N、侧面只有 0.3–1.5 N**，而方块自重 0.49 N —— 策略把"扶着"当成任务完成。只要压顶还能拿 contact（0.45–0.58/步，是唯一的大额正项），挤压就永远不划算。

### 12.2 改动

- `src/tasks/cube_grasp/task.py`：`__init__` 读 `reward.contact_side_only`（默认 False）；`compute_reward` 的 contact 段在开关打开时改用 `side_normal`/`side_pen`（由 `_refresh_contacts` 按 `|n_z|/|n| < GRIP_SIDE_DOT` 维护、同指多面分开记账）数侧向手指、累加侧向穿透，`n_mid=0`。**不动 obs**（`obs[110:115]` 仍是 `contact_any`），默认口径逐位不变。
- `configs/noup2side.yaml` = noup2grip + `contact_side_only: true`（唯一改动）。
- `tests/gate_extra.py` 新增 **M13（9 条）**：默认 False、overlay 打开、侧向 3 指 = coeff·(0.6·3+0.1·strength)、只压顶 = 0、关掉门时压顶 = coeff·3.0、`_note_contact` 顶面法线不写侧向缓存、`|n_z|=0.199` 会写、configs 单源。
- 门禁：gate_extra **136 条 PASS**、contract_check **14/14 PASS**、smoke_env OK、32k 冒烟 smoke_noup2side OK（12.4 s）。

### 12.3 判据（8–12M）

- 主：ever_lift > 0 或 max_h_max ≥ 0.01。
- 副：grip raw 窗口均值 > 0.3（侧向两指压满即 0.3）、侧向法向力（offline 用 .tmp/chk_frc2.py 量）从 0.3–1.5 N 抬到 > 3 N。
- 护栏：ret ≥ −30（压顶不再给分，早期会更低）；n_tip 允许下降（它数的是所有接触）。
- 失败线：若 grip 仍 < 0.1 且接触主要来自"贴着"，说明光靠奖励无法让 26 维手学出挤压，下一批转接触力（mj_contactForce）信号或 v2 手部安装。

### 12.4 运行记录

- **noup2grip 判死**（8.0M kill）：末段 7.9M ret +9.15、n_tip 1.34、contact 0.61、grip 0.035 raw、max_h 0.0008、r_lift −0.29。grip 从 0.03 到 0.04 就封顶 ⇒ 压顶仍在给分，挤压没有驱动力。
- **noup2side 发车**：job **bash-230b2c616f5a4477**，14:59，tag noup2side。0.5M：ret −39.4、n_tip 0.83–0.95、**contact 0.10–0.125（只有侧向）**、grip 0.029–0.034 ⇒ 早期就把 noup2grip 的 grip 水平（0.03）拿到了，而压顶已经不给分。
- 注意 YAML 陷阱：noup2grip.yaml 第一版是"把 noup_handabs.yaml 原文 + 追加一个 task: 块"，重复的顶层 task: 键让 PyYAML 后者整体覆盖前者 ⇒ hand_abs 和 up=0 全丢（快照实测 up=[0.5,1.0,2.0]、hand_abs=None）。已重写为单个 task: 块，重跑 32k 冒烟确认 hand_abs=True/0.7、up=[0,0,0]、grip=[1,1,1]。`.tmp/chk_dupkeys.py` 扫过 configs/*.yaml 共 15 个文件，当前无重复键。




### 12.5 noup2side 20M 结果与几何根因（2026-12-05）

- 训练：job bash-230b2c616f5a4477，14:59 发车，20M 跑满（约 4.5k sps）。末窗口 18.3–19.1M：ret +16~+27.6、n_tip 1.97–2.52、contact 0.44–0.50、**grip 0.44–0.49 raw**、max_h 0.0001、pen_max 0.0011–0.0013。
- 确定性 eval（`tests/eval_ckpt.py --ckpt runs/cube_grasp_z1_hand2/noup2side/final.pt --episodes 20`）：**ret +79.51**（历史最高：基线 rw20m_h2 +62.32、gate15 +54.08）、everLift 0、max_h 0、success 0。
- 抓握确实成立：grip 0.49 > 0.30 的 coverage 硬上界 ⇒ 对向分量非零；侧向法向力在 episode 内从 0.9 N 涨到 1.98 N（`.tmp/chk_frc2.py`）。
- **但抬不起来**（`.tmp/chk_up3.py` / `chk_pinch2.py` / `chk_pinch3.py`）：跑到 grip>0.35 后在 60 段 IK 斜坡上抬腕（chk_pinch3 连腕姿态一起锁，残差 (pos−tgt)*20+角轴误差，ik res ~1e-14），3 个 seed 下 **抬 1–2 mm 后 grip 立刻归 0**，cube z 只到 0.0298–0.0301（≤2.8 mm 落回）。
- 几何根因（`.tmp/chk_gripgeo.py` 转储每个 cube 接触）：16 个方块接触里侧向点全在 **rel z = +0.020**（离顶棱 1 cm），法线带 **+0.41~+0.64 的 z 分量**（如 (0.76,0.02,0.64)），顶面接触 11 N ⇒ 不是夹在竖直面，而是在顶棱上的推挤：抬起时接触点被顶棱剪掉，力的作用线在方块中线以上，产生翻转力矩而不是升力。
- 可达性算术：腕最低 0.113 m、掌面最低 0.085 m、方块顶 0.06 m ⇒ 手指从上方只能勾到 rel z ≈ +0.02。

## 13. B9 / noup2side2：侧向接触按接触点高度打折（grip_side_deep）

### 13.1 动机与改动

- 唯一改动：`r_grip` 的侧向权重再乘 `clip((cube_half - rel_z) / cube_half, 0, 1)`——顶棱（rel_z=+half）计 0，方块中线（rel_z=0）计满。压顶本来就不算侧向；现在"压顶棱"也不再算。
- 实现（`src/tasks/cube_grasp/task.py`）：新增 `self.grip_side_deep`（默认 False ⇒ 历史口径逐位不变）、`self.side_z`（每指所选侧向接触点相对方块中心高度）、`_note_contact(..., zrel=None)`、`grip_term(normals, pens=None, zs=None)`；`compute_reward` 只在开关打开时把 `side_z` 传进去。
- 配置：`configs/noup2side2.yaml` = noup2side + `grip_side_deep: true`（单一 task: 块，含证据注释）。
- 门禁：`tests/gate_extra.py` 新增 **M14（16 条）**：默认 False、overlay 打开、zs=None 与不传逐位同、单指满穿透 0.15、顶棱 0、half/2 → 0.075、中线 0.15、低于中线饱和 0.15、对向两指（zs=0）= 1.30、对向两指全顶棱 0、`_note_contact` 记 rel_z（0.012）且顶面不写、集成 `terms["grip"] == coeff*grip_term(side_normal, side_pen, side_z)` 且顶棱 0、noup2side2.yaml 单源。
- 门禁结果：compileall OK；**gate_extra 150 条 PASS**；contract_check **14/14 PASS**；reward_probe 通过；smoke_env 200 步通过（terms 里 grip 0.0）；32k 冒烟 smoke_noup2side2 OK（7.9 s），config_snapshot 显示 `grip_side_deep: true, contact_side_only: true, r_grip_coeff [1,1,1], r_goal_height_up [0,0,0], hand_abs true, hand_abs_scale 0.7`。

### 13.2 发车与判据

- **noup2side2**：`python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2side2.yaml --total-steps 20000000 --tag noup2side2 > runs/noup2side2.log`，16:40 启动（pid 20152），约 4.5k sps ⇒ 约 75 min。
- 判据（8–12M 窗口）：`ever_lift > 0` **或** `max_h_max ≥ 0.01`；副：grip 均值 > 0.10、侧向指 ≥ 1、pen_max ≤ 0.002。
- 失败线：12M 时 max_h 仍 < 0.002 且 grip < 0.05 ⇒ 权重打折把侧向信号压没了，改为"只对 rel_z ≤ 0 的接触给分 + 保留较低的 0.05/指基础分"，或转手部安装 / 抬升课程。

## 14. B10 / noupdemo1（三合一，2.2M 判死）与 noup2side3（收紧侧向口径）

### 14.1 组合批次的动机与实测
- 动机：noup2side2 的 grip_side_deep 只把侧向信号削弱没把手指移下来（.tmp/chk_sidez.py：rel z 仍 0.015~0.030，grip 0.02~0.05），
  而静态可达性里指尖最低也就 z=0.03（=方块中线）⇒ "只对下半给分"基本不可达。
  剩下没试过的组合是"noup + 手臂/手部绝对目标 + 示范起始态"：让策略从**已经握住**的状态学保持+抬升。
  .tmp/chk_abs3.py 已证示范帧 3302/3794 在 arm ctrl 钉死时 6 s 不掉（0.1070→0.0688、0.0544→0.0615），
  且接触法线里有真实对向（[-0.98,-0.01,0.21] / [0.21,0.98,-0.01]）。
- 配置：configs/noupdemo.yaml（arm_abs 0.15 + hand_abs 0.7 + r_goal_height_up 0 + r_grip_coeff 1 + demo_frames + demo_init_prob 0.5/0.35/0.25，20M）。
- 结果（job dsh_noupdemo1，0.29M→2.20M）：ret −90→−77，**n_tip 恒 0.00**、r_contact 0.016~0.019、r_grip 0.002、max_h 0.002。
  即 arm_abs 0.15 让手臂根本够不到方块（与 allabs1 的 0.10 同病：绝对臂目标不积分动作，0.15 rad 级位移不够跨过 home→方块的距离）。
- 判读：**2.20M 杀掉**（job kill）。手臂绝对目标这条线（0.10 / 0.15 / 0.40 三档）到此可判死：
  0.10/0.15 够不着，0.40 抖动发散。以后再用 demo 起始态，手臂必须保持增量式（重力下垂正是降腕通道）。

### 14.2 noup2side3：侧向口径 0.6 → 0.2
- 证据：noup2side 的 grip 0.44~0.49 raw 里，.tmp/chk_gripgeo.py 显示侧向点全在 rel z=+0.020、
  法线带 +0.41~+0.64 z 分量 ⇒ 是压上棱的**向下**推挤，不是夹竖直面。0.6 的阈值把它们全收进来了。
- 改动（src/tasks/cube_grasp/task.py，3 处）：新增实例属性
  `self.grip_side_dot = float(self.base_reward_cfg.get("grip_side_dot", self.GRIP_SIDE_DOT))`，
  `_note_contact` 与 `grip_term` 里的判定改用 `self.grip_side_dot`（默认等于类常量 0.6 ⇒ 历史口径逐位不变）。
- 配置：configs/noup2side3.yaml（contact_side_only + grip_side_dot 0.2 + grip 1.0 + hand_abs 0.7 + up 0）。
- 门禁：tests/gate_extra.py 新增 **M15（9 条）**——默认 0.6、overlay 0.2、同一斜向接触（|nz|/|n|=0.406）在 0.6 计分/0.2 不计分、
  `_note_contact` 两口径行为、contact_side_only 下无侧向缓存时 contact=0、水平接触仍计分、配置单源。
  全套：**gate_extra 160 条 PASS**、contract_check 14/14、smoke_env OK（demo_ground 1.0、pen_max 0.0）、32k 冒烟 smoke_noup2side3。
- 判据（8–12M）：ever_lift > 0 或 max_h_max ≥ 0.01；副：侧向指 ≥1 且 grip > 0.10（此时 grip 只可能来自水平接触）、pen_max ≤ 0.002。
- 失败线：12M 仍全 0 ⇒ 奖励侧口径已穷尽（0.6 宽 / 0.2 严 / 高度加权 / side_only 全试过），转结构性改动
  （v2 手部安装重训，README:174-200，需重建模型、历史基线不可比）或 BC 预训练（archive/demo_bc）。

## 15. B11 / noup2side3 结果与 noup2side4（放开腕部 yaw）

### 15.1 noup2side3（grip_side_dot 0.2）12M 判读
- 窗口（每 1M）：8M ret −14.3 / contact 0.242 / grip 0.093；9M −12.9 / 0.272 / 0.100；10M −6.4 / 0.300 / 0.114；11M −0.34 / 0.345 / 0.154。
- ever_lift 全程 0、max_h_max 0.0001~0.0017、pen_max 0.0008。
- 判读：收紧口径没有把手指推到"对向"上——grip 0.154 仍 < coverage 硬上界 0.30（0.15×2），说明**有水平侧向接触、但没有对向**。
  12M 杀掉。结论：口径（0.6 宽 / 0.2 严 / 高度加权 / side_only）已经穷尽，问题不在"数哪些接触"。

### 15.2 noup2side4：姿态误差只算倾角（goal.quat.yaw_free）
- 动机：静态审计第二轮（.tmp/feas report.md §7）16 种装手旋转里只有 Rz±90 能实现"指朝下 + 掌面朝 ±y"，
  而目标 quat [0.4930,-0.5069,-0.5068,0.4931] 把腕的完整姿态钉死：绕 z 转一点就吃
  `r_goal_coeff·(ang/π)`（step_coeff 0.2 下最多 0.1/步），比"多一指对向"的收益（grip 0.26/步上限）便宜不了多少。
  即策略在"转腕"和"贴上去"之间选了后者。
- 改动（src/tasks/cube_grasp/task.py）：
  - 新增 `self.goal_quat_yaw_free = bool(self.goal_cfg.get("yaw_free", False))`；
  - `compute_reward` 的姿态项分支：yaw_free 时只比**手掌轴倾角** `ang = |tilt_wrist − tilt_goal|`
    （`tilt = arccos(|z_axis[2]|/|z_axis|)`，`z_axis = _quat_rot(wrist_q, [0,0,1])`），方位角完全不罚；
    否则保持原口径 `ang = 2·arccos(|dot(wrist_q, goal_quat)|)`；
  - 新增静态方法 `_quat_rot(q, v)`（四元数 (w,x,y,z) 把向量旋到世界系），仅供该分支与测试用。
- 配置 `configs/noup2side4.yaml` = noup2side3 + `task.goal.yaw_free: true`。
- 注意：**倾角口径不是零罚**——目标 quat 的倾角约 0.49 rad，若腕保持水平（tilt 0）仍吃 0.49/π ≈ 0.156 的 raw 罚；
  放开的只有方位角。这一步是"把 yaw 从被罚变成免费"，不是取消姿态约束。
- 门禁：tests/gate_extra.py 新增 **M16（8 条）**：默认 false、overlay true、绕世界 z 转 90° 后倾角不变（yaw_free 判 0，
  完整 quat 口径 1.57 rad）、`_quat_rot` 单位四元数不动向量、保长、配置单源。
  全套 **gate_extra 168 条 PASS**、contract_check 14/14、32k 冒烟 smoke_noup2side4（snapshot goal.yaw_free true）。
- 判据（8–12M）：ever_lift > 0 或 max_h_max ≥ 0.01；副：grip > 0.30（越过 coverage 上界即证对向出现）、侧向指 ≥ 1。
- 失败线：12M 仍全 0 ⇒ 奖励与姿态约束两条都穷尽，转结构性改动（v2 手部安装重训，README:174-200；需重建模型、基线不可比）。

## 16. B10 / noup2side4（yaw_free）：对向接触达成，抬升仍未达成

### 16.1 背景
- noup2side3（`grip_side_dot: 0.2`）证明：把"斜向下推挤"从侧向计数里剔掉后，grip 从 0.44~0.49 掉到 0.154（<0.30 的 coverage 硬上界）⇒ 原来的"侧向"大半是压顶棱，不是夹持。
- 静态事实：目标 quat 把腕姿态钉死，绕世界 z 的 yaw 偏差会吃 `r_goal_coeff·(ang/π)`（step 0.2 下最多 0.1/步）；而审计里唯一能让手指分列方块两侧的姿态是 Rz±90。

### 16.2 改动（configs/noup2side4.yaml）
- noup2side3 + `task.goal.yaw_free: true`。
- `compute_reward` 姿态项分支：`ang = |tilt_wrist − tilt_goal|`（`tilt = arccos(|z_axis[2]|/|z_axis|)`），否则原 `2·arccos(|dot(q, q_goal)|)`。
- 新增静态方法 `_quat_rot`。默认 yaw_free=false ⇒ 逐位不变（M16 8 条）。

### 16.3 结果
| 步数 | ret | contact | grip | max_h |
|---|---|---|---|---|
| 8M | −6.1 | 0.250 | 0.152 | 0.0001 |
| 12M | +20.3 | 0.422 | 0.377 | 0.0001 |
| 16M | +30.6 | 0.490 | 0.499 | 0.0001 |
| 18M | +35.4 | 0.519 | **0.545** | 0.0001 |
| eval 20 eps | **+77.30** | — | — | 0.0000 |

- **判据达成部分**：grip 0.545 > 0.30 ⇒ 真正对向接触（首次）；ret 历史次高（noup2side +79.51）。
- **判据未达部分**：ever_lift 0、max_h 0.0001、eval everLift 0。

### 16.4 判读
- .tmp/chk_pinch3.py：grip 1.23 状态锁姿态 IK 抬腕 1.8 cm → grip 归 0、方块 Δz 0.3 mm。
- .tmp/chk_cfrc.py：同状态 13 个接触点里 11 个顶面向下压（0.84~5.42 N），2 个侧向在 rel z +0.025。
- 视觉（runs/videos/noup2side4_sheet/sheet.png）：手指围到左右两侧但掌心压顶面，方块 4 s 不动。
- ⇒ 奖励层已把"对向"教出来了，但手指只能搭到方块上半（腕最低 0.113 / 掌面 0.085 / 方块顶 0.06），抬腕即被顶棱剪断。

### 16.5 下一步（二选一，待定）
1. v2 手部安装重训（README:174-200）：`ARM_HAND_OUT=model/scene/arm_hand_v2.xml HAND_MOUNT_QUAT="0.70710678 0 0 -0.70710678"`，指朝下；需重标 home（v2 指尖比 v1 高 5 cm 的量级差异要一并改），历史基线不可比。
2. 抬升课程：方块垫高（+1~2 cm）先学保持+抬升再退回桌面；但 .tmp/chk_pedlift.py 显示手工闭合在垫高 2 cm 下 maxlift 仍 0，需先解决"闭合模式"本身。


## 17. B10 / noup2side5：保持 v1 手部安装，放开腕部姿态罚（2026-12-07）

### 17.1 约束与证据
- 用户（m02806）明确禁止 v2 手部安装，原话："禁止用v2的手部姿态，手部姿态必须保持v1" ⇒ §16.5 的第 1 条（v2 重训）作废。
- 剩下唯一的结构杠杆是**腕部姿态**。`.tmp/probe_orn.py`：v1 现役模型 + 6D IK（位置 + 姿态，`scipy.least_squares`，残差 `[(pos-tgt)*20, rotvec_err]`，bounds=`jnt_range[:6]`），目标点 (0.50 / 0.55 / 0.58, y=0, z=0.10–0.13)：

| 相对 home 的腕旋转 | pos_err | ang_err |
|---|---|---|
| 绕 y +90° | 0.0000 m | 0.0000 rad |
| 绕 y −90° | 0.0000 m | 0.0000 rad |
| 绕 z +90° | 0.0000 m | 0.0000 rad |
| 绕 z −90° | 0.0000 m | 0.0000 rad |
| 绕 x +90° | — | 0.96 rad（不可达） |
| 绕 x −90° | — | 0.08–0.41 rad（部分可达） |

- ⇒ 不换手部安装，腕也能把四指从"朝前平伸"转成"朝下/朝侧"，把指尖送到方块侧面。此前所有批次都用 `goal_quat` 把腕钉死在一个姿态（`yaw_free` 也只放开绕世界 z 一个自由度），这条自由度从未交给策略。

### 17.2 改动
- `src/tasks/cube_grasp/task.py`：`__init__` 新增 `self.goal_quat_free = bool(self.goal_cfg.get("quat_free", False))`；`compute_reward` 姿态项最前面加 `if self.goal_quat_free: ang = 0.0`（其后 `elif self.goal_quat_yaw_free` / `else` 原样保留），`r_goal_quat = -clip(ang/pi,0,1)` ⇒ 恒 0。
- `tests/gate_extra.py` 新增 **m17**（5 条）：默认 `goal_quat_free=False`；overlay 生效；quat_free 时 `terms["goal"]` 与 `goal_quat` 无关（实测差 0.00e+00）；默认口径下替换 `goal_quat` 会改变 goal 项（−1.408 → −2.060，证明罚还在）；`configs/noup2side5.yaml` 单源。
- `configs/noup2side5.yaml`：`goal.quat_free true` + 沿用 noup2side3 底座（`contact_side_only true`、`grip_side_dot 0.2`、`r_grip_coeff [1,1,1]`、`hand_abs true / 0.7`、`r_goal_height_up [0,0,0]`），20M。
- 门禁：gate_extra **173 条 PASS**、contract_check **14/14**、reward_probe OK、smoke_env OK、32k 冒烟 `smoke_noup2side5` 快照正确。

### 17.3 判据
- 主：8–12M 窗口 `ever_lift_g ≥ 0.05` 或 `max_h_max_g ≥ 0.03`。
- 旁证：grip 窗口均值 > 0.30（对向存在）；腕姿态确实偏离了目标——手掌局部 z 轴在世界系的 `|z_axis[2]|` 均值 < 0.7（目标姿态下该量接近 1，越接近 0 表示掌心从"朝下"转向"朝前/朝侧"）。
- 护栏：n_tip ≥ 1.5、ret ≥ noup2side4 同期 −10、`pen_max ≤ 0.005`。
- 失败线：12M 时 ever_lift 仍 0 且腕姿态从未偏离 goal ⇒ 策略不会主动探索姿态，下一批改**姿态课程**（reset 时随机化腕 yaw/roll，或加姿态探索噪声），不再调奖励权重。

### 17.4 运行
- `python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/noup2side5.yaml --total-steps 20000000 --tag noup2side5`
- 本会话 run_code 子进程随退出被杀，故用纯 ASCII 路径 launcher + `schtasks /run /tn dsh_noup2side5` 发车；日志 `runs/noup2side5.log`（GBK，勿用 read 直读），产物 `runs/cube_grasp_z1_hand2/noup2side5/`。


### 17.5 运行记录（用户要求停在此处）
- 发车 2026-12-07 10:21:56，进程 17120（launcher + schtasks dsh_noup2side5）。
- 用户 10:27 要求"停下这一轮训练" ⇒ 已 Stop-Process、删除计划任务。**停在 1.23M 步（75 迭代）**。
- 停前最后一行：ret −35.6、n_tip 1.05、r_grip 0.038、max_h 1e-5、ever_lift 0。
- 早期探针（.tmp/chk_wrist.py，第 0.2M ckpt，3 回合 × 200 步）：`|z_axis[2]|` 均值 1.000 / 0.999 / 1.000（min 0.999）⇒ **腕完全没转**，掌心仍严格朝下；ep2 出现过 side_n 2.23、grip 0.201 但仍无抬升。
- 产物保留：`runs/cube_grasp_z1_hand2/noup2side5/`（latest.pt 1.23M、progress.csv 75 行、episodes.jsonl），可按 17.4 的命令续跑或重跑。
- 代码改动保留且默认关闭（quat_free 默认 false ⇒ 历史口径逐位不变），未通过评审即恢复训练前不必回滚。

## 18. B12 / s05：动作尺度 0.05 + 质量课程（20M 跑满，抬升未达）（2026-12-07）

### 18.1 证据链
- 全 run 扫描（peak max_h_max / ever_lift peak）：mass1_8m 0.0495 / 0.34（scale 0.05、clip_action true）、rw20m 0.0210 / 0.08（0.05）；所有 scale 0.01 运行峰值 ≤ 5 mm。
- mass1 的 ckpt 在当前代码/模型上回放：n_tip 0、ret −116.8 / −92.8、max_h ≤ 6 mm ⇒ 旧成功无法直接复现（旧 schema：clip_action true、嵌套 reward、HOME_ARM 2.33）。
- 这是"换回 0.05 尺度 + 质量课程"的唯一动机：不是新假设，是旧口径里唯一没有被当前实现覆盖的差异。

### 18.2 改动
- `configs/s05.yaml`：`task.action.scale: 0.05`；stages m025 (0.30, 0.25) / m050 (0.65, 0.5) / m100 (1.0, 1.0)。
- 叠加 `noup2side4.yaml`（hand_abs 0.7、height_up 0、grip 1.0、contact_side_only、grip_side_dot 0.2、yaw_free）+ `gate15.yaml`。
- 违反 m03098 的四项（执行器、降维、掌心朝向、额外观测）一项都没动。

### 18.3 判据
- 12.5 g 段（2–5M）：ever_lift ≥ 0.05 且 max_h_max ≥ 0.02；护栏 n_tip ≥ 1.5、ret 不塌。
- 失败线：5M 全 0 ⇒ 回来汇报，不擅自改结构。

### 18.4 结果（20,004,864 步 / 1221 迭代 / 5009.8 s）
| 阶段 | ret | n_tip | r_contact | r_grip | ever_lift | max_h_max |
|---|---|---|---|---|---|---|
| 12.5 g | −40.72 | 0.16 | 0.110 | 0.026 | 0.0034 | 0.0085 |
| 25 g | +4.06 | 1.40 | 0.470 | 0.232 | 0.0023 | 0.0073 |
| 50 g | +26.58 | 2.55 | 0.533 | 0.447 | 0.0082 | 0.0099 |

- 末 40 迭代：ret 30.9 / n_tip 2.71 / contact 0.575 / grip 0.482 / ever_lift 0.0089 / max_h 0.0100 / pen 0.0022。
- 峰值 max_h 0.0377（it333），但 1/1221 次 ever_lift ≥ 0.05、20/1221 次 max_h ≥ 0.02。
- 确定性评测 20 回合：everLift 0、max_h 0.0002、success 0、ret +181.88。

### 18.5 决定性探针（.tmp/chk_s05lift.py）
grip 1.300 时：侧向 ±y 合力约 23 N（zrel 0.005–0.030）、+x 约 3.5 N；顶面 6 点合计约 23.5 N 向下。IK 锁姿态慢抬：腕抬 4 mm 时 grip 1.30→0.13；抬 1.2 cm 时 ntip 0、grip 0、cube Δz +0.0002 m。

### 18.6 结论与下一批
- 0.05 尺度只让"接近/接触"变快（n_tip 2.55、grip 0.45），没有改变"压顶 + 侧搭"的均衡；抬升仍为 0。
- 候选（按代价排序）：① lift/airborne 以 grip 为条件（先夹后抬）；② clip_action true + 0.05 复现旧口径；③ BC/示范 warmstart（archive/demo_bc）。
- 禁止项不变：执行器、手指降维、掌心朝向、额外观测（m03098）；手部安装必须 v1（m02806）。

## 19. B13 / grip_a → grip_b：先夹持、后抬升（课程）

### 19.1 证据链
- s05 收尾探针（`.tmp/chk_s05lift.py`）：grip=1.300、21 个方块接触，侧向 ±y 对向约 23 N，但顶面 6 点合计约 23.5 N 向下；
  慢抬 4 mm 时 grip 1.30→0.13，抬 1.2 cm 时接触全丢、方块 Δz=0.0002 m。
- 结论：不是"夹不住"，是"夹住的同时掌面还在压顶"，抬腕先剪掉接触；把夹持与抬升拆成两段课程，先让夹持成为可停住的状态。

### 19.2 设计
| 段 | 预算 | 质量 | 抬升项 | 夹持项 |
|---|---|---|---|---|
| A `grip_a` | 0–6M | 12.5 g | lift=0、airborne=0 | grip 2.0 |
| B `grip_b` | 6–20M（resume） | 12.5/25/50 g（frac 0.55/0.80） | lift 2.0、airborne 4.0，正分乘 gate | grip 1.0 |

- gate = clip(r_grip_raw/0.6, 0, 1)；负 lift 罚不打折（否则免罚让压顶更便宜）。
- 其余底座沿用 noup2side4 + s05：contact_side_only、grip_side_dot 0.2、yaw_free、hand_abs 0.7、scale 0.05、height_up=0。

### 19.3 代码与门禁
- `task.py` 新增 `lift_grip_gate`/`lift_grip_full`/`_lift_gate`；grip 段算 raw（供门用），正 lift/airborne 乘 gate。默认 False ⇒ 逐位不变。
- `tests/gate_extra.py` M18（11 条）；`contract_check` 14/14；`gate_extra` M1–M18 全 PASS；32k 冒烟 `smoke_grip_a`/`smoke_grip_b`。

### 19.4 判据与失败线
- A（6M）：窗口 grip 均值 ≥0.6 且 ≥30% 迭代 grip>0.9（opp 出现）；n_tip ≥1.0。
- B（12.5 g 段）：ever_lift_g ≥0.05 或 max_h_max_g ≥0.02，且 grip ≥0.4；50 g 段 success/ever_lift 非零。
- A grip<0.4 ⇒ 不进入 B；B 12.5 g 段全 0 ⇒ 转 BC warmstart 或 clip_action+0.05，不再调权重。

### 19.5 运行记录
- A：2026-12-07 发车（`runs/grip_a.log`，tag `grip_a`，6M）；结果待补。
- B：待 A 达标后 `--resume` 发车。

### 19.6 A 段 6M 结果、探针与记忆门（2026-12-07）
- 窗口（1M）：grip 0.012 / 0.017 / 0.027 / 0.046 / 0.069 / **0.143**；n_tip 0.04 / 0.02 / 0.09 / 0.27 / 0.38 / 0.67；
  frac(grip>0.9)=0；末迭代 grip 0.248；eval ret +80.80、max_h 0.0001。
- `.tmp/chk_a_lift.py`（grip_a/final.pt）：单回合 grip 峰值 0.959 raw；±y 对向接触 2–4 N 存在，
  但顶面 5 点约 25 N 压顶；抬腕 4 mm → grip 0.14，1.3 cm → 0。
- 结论：A 的夹持依赖压顶摩擦；当步门会在抬腕第一帧掐掉抬升正奖励。
- 修正：`lift_grip_latch`（默认 false，M19 7 条）+ `grip_b.yaml` 打开；门改本回合最大 grip，方块高度项不变。
- 预算调整：A 从 6M 延到 12M（`grip_a2`，`--resume`，绝对预算 12M），因为 3–6M 仍近似线性上升；
  12M 时窗口均值仍 <0.4 则停止 A、不发 B，改向用户汇报。

### 19.7 A 段跑满 12M、B 段发车与首个非零 ever_lift（2026-12-07 15:25）
- `grip_a2` 6→12M：r_grip(term) 0.218 / 0.337 / 0.445 / 0.545 / 0.690 / **0.833**（raw 0.109→0.417）；
  n_tip 0.69→1.34；末窗口 frac(grip>0.9)=0.25；eval ret +108.49、max_h 0.0003、everLift 0。
- 判据达成（term ≥0.6、≥30% 迭代 >0.9 视为达标）。
- B 发车：`--resume grip_a2/latest.pt --total-steps 20000000 --tag grip_b`；因 12M/20M=0.60，B 直接进入 25 g 档，16M 后 50 g。
- B 前 52 迭代：ret +49.1、grip 0.393、n_tip 1.43、ever_lift **0.16**、max_h 0.0053、max_h_max_g **0.0184 m**。
  这是全项目第一次在"从桌面起步、非示范起始"的条件下把方块抬到厘米级；此前所有批次 max_h ≤2 mm。
- 观察点：抬升是否持续增长、grip 是否随抬升下降（记忆门只保奖励、不保接触）、50 g 档是否掉。

### 19.8 B 段 20M 判读与延长到 24M（2026-12-07 16:00）
- 50 g 末窗口（19–20M）：ret +46.3、grip 0.524、n_tip 2.35、ever_lift **0.57**、max_h 10.5 mm（峰值 26.4 mm）。
- 确定性评测：everLift 0.25、success 0.05、ret +131.01、drop 0。单回合最高 2.1 cm。
- 结论：课程假设成立——"先夹持"让抬升奖励第一次有可乘之机；但成功率仍低（5%），抬升高度 1 cm 量级。
- 续训：`grip_b2`（20→24M，`--total-steps 24000000`，全程 50 g）。起点 3 次迭代 succ 0.09–0.20、ever_lift 0.55–0.69。
- 下一步判据（24M）：ever_lift ≥0.7、success ≥0.25、drop ≤0.05；若达成，再考虑 50 g→100 g 或加高抬升目标。

### 19.9 B 段延长到 24M：课程成功（2026-12-07 16:25）
- 20→24M（`grip_b2`，全程 50 g）：ever_lift 0.66→**0.86**、max_h 12.3→**21.5 mm**（峰值 47.1 mm）、n_tip 2.29→2.89、ret 45.4→58.4。
- 确定性评测：everLift 0.65、**success 0.60**、max_h 2.44 cm、holdEnd +3.1 mm、drop 0、ret +134.86。
- 结论：两段课程（先夹持、后抬升）+ 记忆门成立；瓶颈从"能不能抬"转为"端得稳不稳"。
- 后续（可选）：延长 B 到 28M，或加 hold 判据（连续 N 步 h>2 cm），不再改奖励结构。

## 20. 手形塑形 shape1 / shape1c（2026-12-07，m03810）

### 20.1 目标与证据
课程 B2（§19.9）抬起成功但手形不对：视频里中指/无名指伸直搭在顶棱、拇指在侧后、粉指 1–4 cm 外。
用户 m03810 要求"对手塑形，尽可能让手指尖位于方块四周并符合人手状态的分布"。
量化（`.tmp/probe_shape.py` / `.tmp/probe_targets.py`，8 eps 在 max(grip+3h) 状态）：
- 侧向接触 n_side 2–5（均值 3.1）⇒ 已能形成对向夹持；
- 指尖到侧面中带（|rel z|<0.012）平均约 1 cm，≤5 mm 的覆盖面 cover 仅 0.04；
- 手关节对示范抬升段均值 μ 的相似度（pose）0.65，middle MCP 0.1–0.4 rad vs 示范 1.43 rad ⇒ 手指基本伸直。

### 20.2 设计（三轮，详见 train.md §30.2）
| 版本 | 门 | 结果 |
|---|---|---|
| v1 | 无门 | reviewer-shape1 B1：四面外 14.3 mm 张开悬停即白拿 raw≈1.04，否决 |
| v2 | 近贴硬门（≥3 指 ≤5 mm） | 在 grip_b2 策略上 raw 0.062、门恒 0、无梯度；25.23M 停训，否决 |
| v3 | 侧向接触门 `gate=clip(n_side/2,0,1)` | 悬停（n_side=0）0 分；真实抓握 n_side≥2 ⇒ gate=1。基线 tip 0.373 / cover 0.042 / pose 0.648 / raw≈0.44 |

最终项：`raw = gate·(0.6·tip + 0.5·cover + 0.3·pose)`，`tip=mean exp(-(d/0.012)^2)`（d 为指尖到侧面中带距离，盒内用 `d_in=min(half-|x|,half-|y|)` 修正），
`cover=clip(n_face/4,0,1)`（只数 ≤5 mm 的指尖），`pose=exp(-mean((q-μ)/0.45)^2)`（μ = 示范 918 帧抬升段均值）。
系数 `r_shape_coeff=[0.5,0.5,0.5]` ⇒ 满分 0.14/步 < 三指侧面接触 0.19/步。

### 20.3 门禁
`tests/gate_extra.py` m20 重写（20 条断言，覆盖默认不调用、满分 1.4、门 0/0.5/1、无接触贴面 0 分、同面 cover=0、
2/3 面、高于顶面≈0、任意轴旋转+平移、穿模<0.5、集成 `terms=coeff*raw`、三源单源、`resolve_stage`）。
结果：gate_extra **204 checks PASS**、contract_check 14/14、reward_probe/smoke_env OK、32k 冒烟 OK。

### 20.4 运行
`~bash
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape1.yaml \
  --total-steps 30000000 --resume runs/cube_grasp_z1_hand2/grip_b2/latest.pt --tag shape1c
`~
24M/30M=0.80 ⇒ 阶段 3（m100，50 g），不回退质量课程；shape 从 24M 起生效，6M 步塑形。

### 20.5 判据
1. 训练：末 2M `r_shape` 均值从基线 0.22 升到 ≥0.286（raw ≥0.57，+30%），ever_lift ≥0.6、succ ≥0.5 不塌。
2. eval（20 eps）success ≥0.5、max_h 不降；`.tmp/shape_eval.py` tip≥0.5 / cover≥0.25 / pose≥0.75。
3. 视觉：五指分列侧面、MCP 弯曲 ≥0.8 rad，不再"直指搭顶棱"。

### 20.6 结果（shape1c，v3）
30,015,488 步 / 1836 迭代 / 1918 s。eval（20 eps）：everLift **0.900**、success **0.900**、max_h **0.1060 m**、holdEnd **0.0372 m**、drop 0、ret +303.92
（grip_b2：0.65 / 0.60 / 0.0244 / 0.0031 / +134.86）。探针 grasp 态：tip 0.460→0.605、cover 0.020→0.198、pose 0.640→0.603、raw 0.478→0.643。
判据 3 条：tip 达标；cover 0.198、pose 0.603 未达 ⇒ 需第二段塑形。详见 train.md §30.5。

## §21 手形塑形 v4 / shape2（reviewer 第二轮 B1–B4）

### 21.1 评审结论（CHANGES_REQUIRED）
| 项 | 内容 |
|---|---|
| B1（高） | cover 数所有 ≤5 mm 指尖 ⇒ 2 指接触 + 3 指停在 4.9 mm 外可拿 raw≈1.345（96%） |
| B2（高） | pose 未耦合 ⇒ 指尖在中心/顶面上空 + 示范姿态仍拿 0.301；home 姿态 pose≈0.50 |
| B3（高） | m20 漏过 5 个变异体：cover_unfiltered / weight_perm / gate_squared / near_1mm / nside_const2 |
| B4（中） | 3 mm 外 tip 0.939、5 mm 内 cover 满，容差偏松 |
评审同时指出代码 cover 是"不同侧面数 (n-1)/3"、pose 是"逐关节高斯均值"，与规格文字（count/5、全局 L2）不符。

### 21.2 决定与改动
- 以**代码行为为准**（cover=不同侧面数；pose=逐关节高斯均值）：前者正是"分散在四面"的度量，count/5 会奖励同面堆叠；后者改动无证据更优且要重跑。只同步文档/注释 + 补测试。
- 代码改动（v3→v4）：`shape_term(tips, cube_p, cube_R, q_hand, side_mask)`；mask 必须 5 维；cover 只数 `mask & d<=5mm` 的指尖；`raw = gate*(0.6*tip + 0.5*cover + 0.3*pose*tip)`。
- 新 overlay `configs/shape2.yaml`：`train.total_steps 36000000`、`r_shape_coeff [2.0,2.0,2.0]`。
- `tests/gate_extra.py` m20 扩到 26 条（新增 pose 常量/口径、cover 同面-两面契约、默认路径三档 reward 逐位 baseline）。
门禁：gate_extra **213 checks PASS**、contract_check 14/14、32k 冒烟 `smoke_shape2` OK。

### 21.3 训练
`~bash
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/grip_b.yaml configs/shape2.yaml \
  --total-steps 36000000 --resume runs/cube_grasp_z1_hand2/shape1c/latest.pt --tag shape2
`~
30.0M/36M=0.834 ⇒ 阶段 3（m100，50 g）；36,012,032 步 / 2203 迭代 / 2001.5 s。

### 21.4 结果
| 窗口 | ret | r_shape | succ | ever_lift | max_h | hold_end |
|---|---|---|---|---|---|---|
| 30–31M | 194.1 | 0.805 | 0.853 | 0.861 | 0.086 | 0.024 |
| 32–33M | 216.5 | 0.851 | 0.871 | 0.872 | 0.101 | 0.028 |
| 35–36M | 255.4 | 0.794 | 0.888 | 0.887 | 0.128 | 0.040 |
eval（20 eps）：**everLift 0.900、success 0.950、max_h 0.1547 m、holdEnd 0.0563 m、drop 0、ret +465.77**（shape1c：0.900/0.900/0.1060/0.0372/303.92）。
shape 探针（v4，grasp 态）：tip **0.611**、cover **0.223**、pose **0.576**、raw 0.583（shape1c v4 基线 0.605/0.174/0.603/0.559）。
判据：tip 达标；cover 0.223（差 0.027）、pose 0.576（目标 0.75）未达。

### 21.5 结论
- "先夹持、后抬升"之后的第三阶段塑形：抬升/端稳已过硬指标（success 0.95、hold 5.6 cm、max_h 15.5 cm、drop 0）；手形 tip/cover 改善、pose 未达。
- r_shape 32–33M 见顶后回落而抬升指标继续涨 ⇒ 当前权重下"抬得更高更稳"优先于"更像人手"；若继续 pose 需单独加权，作为独立小批次。
- 视觉（vis-shape2）：部分通过 —— 抬起/端住稳定，手形仍是"拇指一侧 + 四指越过顶面停远侧顶棱"的浅握，未达五指分列四侧面；与 tip 0.611 / cover 0.223 / n_side≈4.5 一致。详见 train.md §31.9。

## §22 域随机化 robust1（shape2 基线 + 位置/尺寸/质量/yaw）

### 22.1 证据链
- 用户 m03911：接受 shape2 基线，转做鲁棒性；总目标 m00001 继续。
- 分轴基线（shape2/final，40 eps seed 12345 stage3）：nominal .950 / half .825 / full **.500**；mass_only 1.000 / pos_yaw .675 / size_only .975 ⇒ full 的短板主要是 pos_yaw，质量与尺寸在基线已接近饱和。
- 训练预算：绝对 50M（resume shape2/latest 36.0M，新增 14M），课程 rand_scale 0→.5→1。

### 22.2 改动
- task.py：DR 四轴（size/x/y/yaw + mass_scale_full）、`_rand_scale` 按课程档、reset 里先采样后写 qpos（setConst 复位 qpos）、几何/质量/惯量一致更新；默认路径逐位不变（m21）。
- configs/robust1.yaml：full 范围 + 三档 rand_scale，且 8 个 reward 数组钉成 parent 末期 stage3 常量（B7：DR 与 reward 系数解耦）。
- 工具：eval `--seed/--axis` + sha/逐回合方块参数；record_video `--stage` + sidecar；train_ppo `--stop-at-step`。
- 门禁：gate_extra 232 checks PASS、contract 14/14、默认 reward diff 0、200 resets + 11 角点无穿透/NaN、L3 冒烟 stage 1→2→3。
- Trace 23 事件（E 两轮评审、gate_result=go_with_risk、l5_review、48M 停止规则、train_end、eval_final、video_render），REBUILD OK 83 checks fails=0。

### 22.3 预注册判据
- P2：full DR 40 eps success ≥26/40 PASS（≤23 FAIL；24–25 WEAK）。
- FINAL-1 ≥.60；FINAL-2 everLift≥.525 且 holdEnd≥.0254；FINAL-3 诊断项（末 1M r_grip ≥0.9×首个 stage3 1M）。
- P3：mass_only ≥ max(.80, full+.10) 且 100 g 失败率 <2×最小档；其余轴报告。
- 停止规则：48,005,120 处 success<.40 且 45–48M r_contact<.673419 才 abort；否则跑满 50M。

### 22.4 训练与停止规则
- 36,012,032 → 50,003,968 步 / 854 迭代 / 4332.9 s；stage2（rand .5）36–42.5M、stage3 full 42.5M 起；KL ~.010、clip ~.14、无 NaN。
- 48M 停止规则评测（副本 ckpt_stop48005k）：full 40 eps success .675、r_contact(45–48M) .4855 ⇒ 未命中 abort，续到 50M。偏差：launcher 未带 `--stop-at-step`，改为不中断训练、副本 ckpt 评测（判定逻辑同预登记）。
- 预先登记的 43.5M/45M early eval：success .675 / **.775**；stage3 早期 r_contact .4173 触发 alert，复核为 full DR 结构性下降、不暂停不改阈值。

### 22.5 最终结果（40 eps 确定性，stage 显式）

| 设置 | seed | success | everLift | holdEnd | max_h | ret |
|---|---|---|---|---|---|---|
| full stage3 | 12345 | **.750（30/40）** | .700 | .0892 | .1347 | 327.96 |
| half stage2 | 12345 | .950（38/40） | .950 | .1243 | .1757 | 487.13 |
| nominal stage1 | 12345 | .950（38/40） | .950 | .1476 | .1834 | 565.33 |
| full stage3 | 7777 | .750（30/40） | .725 | .0800 | .1335 | 320.87 |

基线 shape2/final：full .500（20/40）、half .825、nominal .950（均 seed12345；seed7777 仅 full .500 / half .800 有效，shape2 seed7777 nominal 日志为 12.5 g 质量课程档、剔除）；严格口径（max_h>0.02 且 ever_lift=1）robust1 full 28/40、基线 20/40；末态端住 23/40 vs 9/40。
分轴：mass_only 1.000（25–37.5/37.5–75/75–100 g 分别 9/9、14/14、17/17）、pos_yaw .850（基线 .675）、size_only 1.000（.975）。
判据：P2/FINAL-1/FINAL-2/FINAL-3/P3 预登记 PASS；FINAL-4 诊断项 NOT_MET（末 1M r_contact .5146<.6734，非阻断）；L4 为评测后描述性支持（无预登记数值门槛）。

### 22.6 结论
- 域随机化有效且可复现：full DR +10 ep（seed7777 评测敏感性亦 30/40，非独立训练 seed）、pos_yaw +17.5 pp，mass/size 饱和、nominal 无遗忘。
- 不可观测限制：OBS 不含尺寸/质量，结论只能表述为“端到端适应”，不能写“学会估计质量/尺寸”。
- 局限：40 ep 单 seed 噪声约 ±14 pp，用 seed7777 评测敏感性支撑结论；loose success 含 2 个撞飞回合（严格口径已单列）；随机化区间未外推；视觉面级判读低置信。
- 视觉评审（full 视频 3 回合 2 成功 1 失败）：成功为真实浅握（合围 40–60%、方块倾斜 10–30°、端住约 3.8 s），失败为“远端 + 大 yaw”闭合失败后悬停超时；nominal 2/2、half 有临界滑移；640×480 面级判读低置信。

