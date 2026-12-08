# 恢复 demo/BC 钩子

剥离时删除的代码块如下（原样加回即可），涉及 3 个文件。

## 1. `src/algorithms/ppo.py`

在 `__init__` 末尾（`self.batch_size = ...` 之后）加：

```python
        # 示范引导（DAPG 风格）：在 actor 上加 MSE(pi(s), a_demo) 项，系数线性衰减到 0
        self.bc_coef = 0.0
        self._demo = None

    def set_demo(self, obs, act):
        self._demo = {"obs": torch.as_tensor(obs, dtype=torch.float32),
                      "act": torch.as_tensor(act, dtype=torch.float32)}

    def set_bc_coef(self, c):
        self.bc_coef = float(c)
```

`stats` 字典里加 `"bc_loss": 0.0`，`update()` 里 `loss = ...` 之后加：

```python
                if self._demo is not None and self.bc_coef > 0:
                    nd = self._demo["obs"].shape[0]
                    didx = torch.randint(0, nd, (min(mb, nd),))
                    pred = self.model.actor(self.model.actor_input(self._demo["obs"][didx]))
                    bc_loss = ((pred - self._demo["act"][didx]) ** 2).mean()
                    loss = loss + self.bc_coef * bc_loss
                    stats["bc_loss"] = stats.get("bc_loss", 0.0) + float(bc_loss.detach())
```

## 2. `src/train/train_ppo.py`

`ppo = PPO(...)` 之后：

```python
    bc0 = float(pcfg.get("bc_coef", 0.0))
    bc_decay = float(pcfg.get("bc_decay_frac", 0.5))
    if pcfg.get("demos") and bc0 > 0:
        dd = np.load(pcfg["demos"])
        ppo.set_demo(dd["obs"], dd["act"])
```

迭代循环里（`lr_now` 之前）：

```python
        if bc0 > 0:
            ppo.set_bc_coef(bc0 * max(0.0, 1.0 - frac / max(1e-6, bc_decay)))
```

## 3. `src/tasks/cube_grasp/task.py`

- `__init__`：加载 `reset.demo_frames`（npz → `self._demo`）。
- `reset()` 末尾：按 `reset.demo_init_prob` 用示范帧覆盖 qpos/qvel/ema/last_action 并重算 `_ever_lift/_max_h/_cube_start_xy`。
- `_on_stage_change()`：逐档覆盖 `demo_init_prob`。

完整原文见 git 历史或本目录的 `task_hooks.py.txt`。
