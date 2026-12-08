# 代码架构

```
configs/            纯 YAML 参数（base + overlay 叠加，后者覆盖前者）
model/scene/        arm_hand.xml（build_model.py 生成）
src/
  utils/config.py       深度合并多个 yaml -> dict
  utils/logger.py       progress.csv / episodes.jsonl / ckpt
  envs/mujoco_env.py    单环境封装：reset/step/render、frame_skip 插值、动作管线、critic 特权
  envs/vec_env.py(x)    src/train/vec_env.py：16 个子进程（spawn），每进程 1 个 MujocoEnv
  tasks/registry.py     name -> Task 类
  tasks/base_task.py    关节索引、位姿预设、cmd 限位
  tasks/cube_grasp/task.py  观测 122、动作 26、8 项奖励、终止/超时、stage 切换、指标
  algorithms/module.py  ActorCritic（actor 112 / critic 122，LayerNorm+ELU，正交初始化）
  algorithms/ppo.py     GAE、clip、value_clip、KL 早停、梯度裁剪
  algorithms/storage.py RolloutBuffer
  train/train_ppo.py    CLI 入口：建环境、采样、更新、存盘、进度打印
  train/vec_env.py      子进程池 + 自动 reset + 指标汇总
tests/                contract_check / reward_probe / gate_extra / smoke_env / eval_ckpt
scripts/              建模、诊断、录像（生产链路不依赖它们）
archive/demo_bc/      已剥离的示范/BC/DAgger 实验（见其 README）
```

## 一次 step 的数据流

1. `vec_env` 从 16 个子进程收 `obs(122)`；`train_ppo` 把 `obs[:, :112]` 喂 actor、`obs` 喂 critic。
2. actor 输出 26 维均值 + 学习到的 log_std，采样 `a∈[-1,1]^26`（`env.clip_action` 时先裁剪）。
3. `task.compute_ctrl(a)`：`target = q + scale⊙a`（臂 0.01、手 `hand_scale` 0.05）→ clip 关节限位 →
   `ema = 0.5·ema + 0.5·target` → 在 `frame_skip=10` 个物理步内线性插值写 `ctrl`。
4. 每 10 个物理步返回一次：`obs`、`r = clip(step_coeff·Σ wᵢrᵢ, ±20)`、`done/trunc`、`info`（奖励分项 + 指标）。
5. `PPO.update`：GAE(γ=0.998, λ=0.98) → 5 epoch × 512 minibatch → KL>0.02 提前退出 → 记录 stats。
6. `train_ppo` 每迭代把 `ret/len/ever_lift/hold_end/max_h/n_tip_contact/r_*/entropy/kl/...` 写进
   `progress.csv`，每 500k 步存 `ckpt_Nk.pt`，最优回报存 `best.pt`，结束存 `final.pt`。

## 配置分层

```bash
# 基础（与描述.txt 对齐）
python -m src.train.train_ppo --config configs/cube_grasp.yaml --tag base

# 叠加实验档（后者覆盖前者）
python -m src.train.train_ppo --config configs/cube_grasp.yaml configs/opt_airborne.yaml configs/opt_hand.yaml --tag exp
```

| 文件 | 作用 |
|---|---|
| `configs/cube_grasp.yaml` | 基础档：参考实现口径（scale 0.01 / hand_scale 0.05、r_airborne_coeff 2/4/4） |
| `configs/opt_airborne.yaml` | r_airborne 权重 2.0（提高抬升收益，非字面值） |
| `configs/opt_hand.yaml` | 手部动作尺度 0.15（缩短楔入时间，非字面值） |
| `configs/opt_b.yaml` / `opt_c.yaml` | 历史优化档（h0、log_std、entropy 覆盖） |
| `configs/fix2.yaml` | 8M 单档训练档（配合上面两个 opt 档） |
| `configs/ref_run4.yaml` / `ref_run5.yaml` | 用户提供的参考配置口子 |
| `configs/stage_v1.yaml` / `stage_mass.yaml` | 三档奖励课程 / 质量课程 |

## 入口

| 命令 | 用途 |
|---|---|
| `python -m src.train.train_ppo --config ... --tag ...` | 训练（必须用 `-m`，直接跑 .py 会相对导入失败） |
| `python tests/contract_check.py` | 14 项契约（obs/动作/奖励/配置/ckpt） |
| `python tests/gate_extra.py` | M1–M6（配置生效、热启动、EMA、种子、stage 合并、续训） |
| `python tests/reward_probe.py` | 奖励分项探针 A–F |
| `python tests/smoke_env.py` | 单环境冒烟（NaN/维度/时延） |
| `python tests/eval_ckpt.py --ckpt ...` | 确定性评估（everLift / holdEnd / max_h / 接触） |
| `python scripts/record_video.py --ckpt ... --skip N` | 录像（`--skip` 对齐 eval 的回合序号） |
