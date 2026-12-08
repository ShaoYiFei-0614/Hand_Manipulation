# 奖励实现与梯度分析（Z1 + Hand2 方块抓取）

> 生成时间 2026-12-02。所有数值均可由 `scripts/reward_grad.py` 复现。

## 1. 总式子

```
R_step = clip( step_coeff * Σ_i w_i * t_i , -20 , +20 ) + fail_penalty
step_coeff = 500 / (250 * 10) = 0.2        (configs/cube_grasp.yaml: task.reward.step_coeff)
fail_penalty = -10 (只在终止那一步)
```

观测/动作与奖励的衔接：

- 动作 `a`（26）→ 目标 `q + 0.05a` → clip 关节限位 → EMA(α=0.5) → 10 个 mj_step 内线性插值；
- 每一步奖励都只看**该控制步结束后的状态**（`src/envs/mujoco_env.py:73-88`）。

## 2. 逐项实现（当前代码）

| 项 | 代码位置 | 实现 | 取值域 | 备注 |
|---|---|---|---|---|
| goal | task.py:281-323 | `xy_good + ori_good + z_good - 0.88`（legacy）；`z_win - 0.88 - xy_pen - ori_pen`（spec_neg） | legacy [-0.88, 2.12]；spec [-1.88, 0.12] | 见 §4 |
| reach | 325-329 | `-(1-exp(-mean(d)²/0.06))`，d=指尖到方块盒表面距离 | [-1, 0] | 盒内计 0 |
| contact | 331-343 | `0.6·Σtip + 0.25·Σ(distal+mid) + 0.1·min(pen/0.005,1)`，clip [0,3] | [0, 3] | 阶跃项 |
| lift | 345-354 | `25·σ(200·h_p·gate)·h_p`，gate=r_contact-2>0 且 h_p=h-0.005>0 | [0, 1] | h0 被下调（描述 0.01） |
| airborne | 356-359 | `clip(20·h, 0, 2)`，h=方块最低角点高度 | [0, 2] | 主推力 |
| max_height | 361-365 | `w·max(h_peak)`，默认 w=0 | 0 | 描述外的附加项 |
| cube_ofr | 367-373 | `-w·clip((d-0.3)/0.1)`，默认 w=0 | 0 | 描述外的附加项 |
| move | 375-381 | `-0.0015·(Σq̇² + Σ|τq̇| + Σa²)`，clip ±1 | [-1, 0] | |
| cube_move | 383-391 | `-k·(max(0,|v_xy|-0.35) + 0.1·max(0,|ω|-8))`，k=2（抓稳 ×0.2） | [-5, 0] | 阈值外为 0 |
| hand_pos | 393-397 | `-mean(clip(-q/0.2,0,1))`，20 个手关节 | [-1, 0] | 只罚负角 |
| timeout | 415-420 | `100·0.2·(s·h_max + (1-s)·h)`，s=0 | 一次性 | |

## 3. 梯度∂t/∂s（解析）与实测

### 3.1 解析

记 u = 单位向量（方块→指尖均值），h = 方块最低角点高度，z = 方块中心高度。

| 项 | ∂t/∂s | 数值（默认参数，工作点） |
|---|---|---|
| goal.xy（legacy） | ∂/∂cube_xy = +20·u（d>0.02 时）；死区内 0 | +20 /m |
| goal.xy（spec_neg） | ∂/∂cube_xy = -20·u（漂移>0.02 时）；死区内 0 | 0（漂移 0） |
| goal.ori | -1/π 每弧度 | -0.318 /rad |
| goal.z | 0.5k[sech²(k(z-z_lo)) - sech²(k(z_hi-z))]，k=40 | z=0.03 时 +7.9 /m；z=0.06 时 +17.3 /m |
| reach | -(2m/0.06)·exp(-m²/0.06) | m=0.05 时 -1.4 /m |
| contact | 0（几乎处处）；穿透段 +20 /m（≤5 mm） | 阶跃 0.6/指 |
| lift | 25[σ + 200·gate·h_p·σ(1-σ)] | h_p=10 mm 时 +27 /m |
| airborne | +20 /m（h<0.1），之后 0 | +20 /m |
| move | -0.003a_i；-0.003q̇ | |
| cube_move | -k·v̂（|v|>0.35 m/s），否则 0 | |
| hand_pos | +1/(0.2·20)=+0.25 /rad（q<0 且 -q<0.2） | +0.25 /rad |

### 3.2 实测（`scripts/reward_grad.py`，中心差分，状态 = home 悬停，方块在地）

```
cube_x (m):      dT/ds +20.76   → dR/ds +4.15     (全部来自 goal.xy，legacy)
cube_z (m):      dT/ds +14.99   → dR/ds +3.00     (airborne +9.23, goal.z +5.76)
index_mcp (rad): dT/ds +0.34    → dR/ds +0.07     (goal +0.32, reach +0.02)
```

三点值得注意：

1. **legacy 的 goal.xy 梯度方向是"把方块往手里拽"**：d = |指尖均值 − 方块|，指尖均值在方块 +x 侧 5 cm，所以方块 +x 移动 1 mm 就让 xy_good 涨 0.02，每步 +0.004、整回合 +1。策略学到的正是"手往前推、方块跟着走"。
2. **单步奖励的绝对值只有 0.10**，而梯度是 4 /m 量级 → 只要方块挪 2–3 cm，回报就能翻倍，比抓起来便宜。
3. **指关节的梯度只有 0.07/rad**：闭合手指（0.3 rad）在 250 步里最多换 0.02/步，比接触的那一次阶跃（0.6/步）小一个数量级 → 策略没有连续梯度去"慢慢合拢"，只能靠探索撞上接触。

开启 `spec_goal`（`configs/spec_goal.yaml`）后：

```
hover 单步奖励: +0.1046 → -0.1680      (goal 从 +0.546 变成 -0.87)
cube_x 梯度:    +20.76  → +0.77        (goal.xy 在 2 cm 死区内为 0)
```

即"悬停不动"从"每步白拿 0.10"变成"每步倒扣 0.17"，而"把方块推着走"不再有正梯度。

## 4. 与 描述.txt 的偏差（审查结论）

| # | 位置 | 偏差 | 影响 | 状态 |
|---|---|---|---|---|
| B1 | task.py:65-67 | `task.goal.*` 从未被读取（reward 只读 `task.reward.goal.w`），xy_tol/z_lo/bias/ori_source/z_source 全部走默认值 | **严重**：所有 goal 调参无效 | 已修（__init__ 合并） |
| B2 | task.py:302 | xy/ori 被写成"越好越加分"，描述是"`-clip(...)`、`-angle/π`"惩罚 | **严重**：悬停白拿 +0.55/步 | 已加 `goal.spec_neg` 开关 |
| B3 | task.py:328 | `mean(d)²` 而非 `mean(d²)` | 轻微 | 待定 |
| B4 | task.py:339 | mid 项统计 distal+mid 共 10 个 body（描述"中间指节"=5），上限 2.5 而非 1.25 | 中：r_contact 更易过 3、lift 门控更松 | 待定 |
| B5 | task.py:386 | cube_move 阈值 0.35 m/s，慢推（6 mm/s）为 0 | 中：闭合推走方块不受罚 | 待定 |
| B6 | task.py:338 | 接触项是阶跃函数，梯度几乎处处为 0 | 设计问题 | 用穿透项软化或加"接近奖励" |

## 5. 为什么"几毫米"会致命

- 奖励在毫米尺度上**没有梯度**：xy 有 2 cm 死区、cube_move 有 0.35 m/s 死区、contact 是阶跃；
- 奖励在毫米尺度上**有错误梯度**：legacy xy 奖励"方块靠近手掌"，方向恰好是"把方块推走"；
- 策略的回报上限主要来自 airborne（+20/m）和 contact（0.6/指），而这两项都要"先抓住"；在抓住之前，唯一能稳定拿分的是悬停（legacy +0.10/步）和摸一下（+0.6/步）。

因此策略停在"手压在方块上、手指贴着方块"的局部最优，并不需要毫米级对位；真正缺的是"闭合即锁死"的力学与奖励。

## 6. 复现命令

```bash
python scripts/reward_grad.py                                    # legacy
python scripts/reward_grad.py configs/cube_grasp.yaml configs/spec_goal.yaml   # spec_neg
```
