# -*- coding: utf-8 -*-
"""Actor / Critic 网络（手写 MLP：Linear -> LayerNorm -> ELU）。"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def orthogonal_init(layer, gain=1.0):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.constant_(layer.bias, 0.0)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, out_gain=1.0):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.LayerNorm(h), nn.ELU()]
            last = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(last, out_dim)
        self.apply(lambda m: orthogonal_init(m, 1.0))
        nn.init.orthogonal_(self.head.weight, out_gain)
        nn.init.constant_(self.head.bias, 0.0)

    def forward(self, x):
        return self.head(self.trunk(x))


class ActorCritic(nn.Module):
    """actor 吃去掉特权段 [priv_start:priv_end] 的观测，critic 吃满 obs_dim。"""

    def __init__(self, obs_dim=122, act_dim=26, hidden=(512, 256, 128),
                 priv_start=74, priv_end=84, log_std_init=-1.0,
                 log_std_min=-2.3, log_std_max=0.3, symmetric=False,
                 hand_start=6, hand_std_gain=1.0):
        super().__init__()
        self.priv_start = int(priv_start)
        self.priv_end = int(priv_end)
        # 对称模式：actor 也吃满 122 维（参考配置 run4 从头训时的做法），
        # 后续后训练再切回非对称 112 维（run5 init_from run4/best.pt）。
        self.symmetric = bool(symmetric)
        if self.symmetric:
            self.actor_obs_dim = int(obs_dim)
        else:
            self.actor_obs_dim = obs_dim - (self.priv_end - self.priv_start)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.actor = MLP(self.actor_obs_dim, hidden, act_dim, out_gain=0.01)
        self.critic = MLP(obs_dim, hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.ones(act_dim) * float(log_std_init))
        # 手部加权探索：给手关节（默认 6:）的 std 乘一个固定增益。
        # 臂 6 维决定落点、需要细粒度；手 20 维决定"什么时候夹住"，需要更大幅度的试探。
        # 增益做成非持久 buffer：不进 state_dict，旧 ckpt 仍能 strict 加载。
        gain = float(hand_std_gain)
        bias = torch.zeros(act_dim)
        if gain > 0 and int(hand_start) < act_dim and abs(gain - 1.0) > 1e-9:
            bias[int(hand_start):] = float(np.log(gain))
        self.hand_std_gain = gain
        self.register_buffer("log_std_bias", bias, persistent=False)

        if self.symmetric:
            idx = np.arange(obs_dim)
        else:
            idx = np.concatenate([np.arange(0, self.priv_start), np.arange(self.priv_end, obs_dim)])
        self.register_buffer("actor_idx", torch.as_tensor(idx, dtype=torch.long))

    # ------------------------------------------------------------------
    def actor_input(self, obs):
        return obs.index_select(-1, self.actor_idx)

    def dist(self, obs):
        log_std = (self.log_std + self.log_std_bias).clamp(self.log_std_min, self.log_std_max)
        return Normal(self.actor(self.actor_input(obs)), log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)

    def evaluate(self, obs, actions):
        d = self.dist(obs)
        return d.log_prob(actions).sum(-1), d.entropy().sum(-1), self.value(obs)


def load_warmstart(model, state_dict, priv_start=74, priv_end=84):
    """把 122 维输入的 actor 权重按列切掉 [priv_start:priv_end] 变成 112 维。"""
    sd = dict(state_dict)
    key = "actor.trunk.0.weight"
    if key in sd:
        target_in = int(model.actor.trunk[0].weight.shape[1])
        w = sd[key]
        if w.shape[1] != target_in and w.shape[1] == int(getattr(model, "obs_dim", -1)):
            keep = torch.cat([w[:, :priv_start], w[:, priv_end:]], dim=1)
            if int(keep.shape[1]) == target_in:
                sd[key] = keep.contiguous()
    model.load_state_dict(sd, strict=False)
    return model
