# -*- coding: utf-8 -*-
"""Rollout 缓存 + GAE。"""
import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, steps, num_envs, obs_dim, act_dim, device="cpu"):
        self.T = int(steps)
        self.N = int(num_envs)
        self.obs = np.zeros((self.T, self.N, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.T, self.N, act_dim), dtype=np.float32)
        self.logprobs = np.zeros((self.T, self.N), dtype=np.float32)
        self.values = np.zeros((self.T, self.N), dtype=np.float32)
        self.rewards = np.zeros((self.T, self.N), dtype=np.float32)
        self.dones = np.zeros((self.T, self.N), dtype=np.float32)
        self.ptr = 0
        self.device = device
        self.advantages = None
        self.returns = None

    def add(self, obs, actions, logprobs, values, rewards, dones):
        t = self.ptr
        self.obs[t] = obs
        self.actions[t] = actions
        self.logprobs[t] = logprobs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.ptr += 1

    def full(self):
        return self.ptr >= self.T

    def compute_gae(self, last_values, gamma=0.998, lam=0.98):
        assert self.ptr == self.T, "rollout 未填满: %d/%d" % (self.ptr, self.T)
        adv = np.zeros(self.N, dtype=np.float32)
        advs = np.zeros_like(self.values)
        for t in reversed(range(self.T)):
            nonterm = 1.0 - self.dones[t]
            next_v = last_values if t == self.T - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_v * nonterm - self.values[t]
            adv = delta + gamma * lam * nonterm * adv
            advs[t] = adv
        self.advantages = advs
        self.returns = advs + self.values
        return self.advantages, self.returns

    def flat(self, arr):
        return torch.as_tensor(arr.reshape(-1, *arr.shape[2:]), dtype=torch.float32, device=self.device)

    def tensors(self):
        return dict(
            obs=self.flat(self.obs),
            actions=self.flat(self.actions),
            logprobs=self.flat(self.logprobs),
            values=self.flat(self.values),
            advantages=self.flat(self.advantages),
            returns=self.flat(self.returns),
        )

    def reset(self):
        self.ptr = 0
        self.advantages = None
        self.returns = None
