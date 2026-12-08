# -*- coding: utf-8 -*-
"""PPO：clip 目标 + value clip + KL 早停。"""
import numpy as np
import torch
import torch.nn as nn


class PPO:
    def __init__(self, cfg, model, optimizer):
        self.cfg = cfg
        self.model = model
        self.opt = optimizer
        self.gamma = float(cfg.get("gamma", 0.998))
        self.lam = float(cfg.get("lam", 0.98))
        self.clip = float(cfg.get("clip", 0.2))
        self.value_clip = float(cfg.get("value_clip", 0.2))
        self.target_kl = float(cfg.get("target_kl", 0.02))
        self.entropy_coef = float(cfg.get("entropy_coef", 0.005))
        self.value_coef = float(cfg.get("value_coef", 0.5))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 0.5))
        self.epochs = int(cfg.get("epochs", 5))
        self.batch_size = int(cfg.get("batch_size", 512))
    def update(self, buf):
        adv, ret = buf.compute_gae(self._last_values, self.gamma, self.lam)
        data = buf.tensors()
        n = data["obs"].shape[0]
        idx = np.arange(n)

        mb = min(self.batch_size, n)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0,
                 "clip_frac": 0.0, "grad_norm": 0.0, "n_updates": 0, "early_stop": 0.0}
        adv_np = adv.reshape(-1)
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            stop = False
            for start in range(0, n, mb):
                bidx = idx[start:start + mb]
                if len(bidx) < 2:
                    continue
                b = {k: v[bidx] for k, v in data.items()}
                a_mean = b["advantages"]
                a_std = adv_np[bidx].std() + 1e-8
                b["advantages"] = (a_mean - a_mean.mean()) / max(a_std, 1e-8)

                logp, ent, val = self.model.evaluate(b["obs"], b["actions"])
                ratio = torch.exp(logp - b["logprobs"])
                surr1 = ratio * b["advantages"]
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * b["advantages"]
                policy_loss = -torch.min(surr1, surr2).mean()

                if self.value_clip > 0:
                    v_clipped = b["values"] + torch.clamp(val - b["values"], -self.value_clip, self.value_clip)
                    v_loss = 0.5 * torch.max((val - b["returns"]) ** 2, (v_clipped - b["returns"]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((val - b["returns"]) ** 2).mean()

                entropy = ent.mean()
                loss = policy_loss + self.value_coef * v_loss - self.entropy_coef * entropy

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    kl = (b["logprobs"] - logp).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.clip).float().mean().item()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += v_loss.item()
                stats["entropy"] += entropy.item()
                stats["kl"] += kl
                stats["clip_frac"] += clip_frac
                stats["grad_norm"] += float(gn)
                stats["n_updates"] += 1

                # 早退阈值用 1.5×target_kl：单个 minibatch 的 KL 噪声尖峰不该截断整轮
                # （实测按 1× 截断时每轮只用 10–20/160 个 minibatch，样本利用率 6–12%）
                if self.target_kl > 0 and kl > 1.5 * self.target_kl:
                    stop = True
                    break
            if stop:
                stats["early_stop"] = 1.0
                break

        n_up = max(1, stats["n_updates"])
        for k in ("policy_loss", "value_loss", "entropy", "kl", "clip_frac", "grad_norm"):
            stats[k] /= n_up
        stats["lr"] = self.opt.param_groups[0]["lr"]
        return stats

    _last_values = None

    def set_last_values(self, v):
        self._last_values = np.asarray(v, dtype=np.float32)
