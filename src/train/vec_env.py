# -*- coding: utf-8 -*-
"""spawn 子进程向量环境（Windows 必需 spawn；本模块不得 import torch）。"""
import multiprocessing as mp

import numpy as np

from ..envs.mujoco_env import MujocoEnv


def worker_loop(conn, cfg, seed):
    try:
        env = MujocoEnv(cfg, seed=seed)
        obs, _ = env.reset()
        ep_ret, ep_len = 0.0, 0.0
        while True:
            cmd, payload = conn.recv()
            if cmd == "step":
                obs, r, done, trunc, info = env.step(payload)
                ep_ret += r
                ep_len += 1
                if done or trunc:
                    info["ep_return"] = ep_ret
                    info["ep_len"] = ep_len
                    info.update(env.task.get_metrics())
                    obs, _ = env.reset()
                    ep_ret, ep_len = 0.0, 0.0
                conn.send(("ok", (obs, r, done, trunc, info)))
            elif cmd == "reset":
                obs, _ = env.reset()
                ep_ret, ep_len = 0.0, 0.0
                conn.send(("ok", (obs, env.act_dim)))
            elif cmd == "stage":
                env.set_stage(int(payload))
                conn.send(("ok", None))
            elif cmd == "close":
                conn.send(("ok", None))
                break
            else:
                conn.send(("err", "unknown cmd %r" % (cmd,)))
    except Exception as e:  # noqa: BLE001
        import traceback
        conn.send(("err", traceback.format_exc()))
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass


class SubprocVecEnv:
    def __init__(self, cfg, num_envs, seed=0):
        ctx = mp.get_context("spawn")
        self.num_envs = int(num_envs)
        self.parents = []
        self.procs = []
        for i in range(self.num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker_loop, args=(child, cfg, seed + 1000 * i), daemon=True)
            p.start()
            child.close()
            self.parents.append(parent)
            self.procs.append(p)
        self.obs_dim = None
        self.act_dim = None

    def _recv(self, conn):
        tag, payload = conn.recv()
        if tag == "err":
            raise RuntimeError("worker 失败:\n%s" % payload)
        return payload

    def reset(self):
        for c in self.parents:
            c.send(("reset", None))
        payloads = [self._recv(c) for c in self.parents]
        obs = [p[0] for p in payloads]
        self.obs_dim = len(obs[0])
        self.act_dim = int(payloads[0][1])
        return np.stack(obs).astype(np.float32)

    def step(self, actions):
        actions = np.asarray(actions)
        for c, a in zip(self.parents, actions):
            c.send(("step", a))
        out = [self._recv(c) for c in self.parents]
        obs = np.stack([o[0] for o in out]).astype(np.float32)
        rew = np.array([o[1] for o in out], dtype=np.float32)
        done = np.array([o[2] for o in out], dtype=np.float32)
        trunc = np.array([o[3] for o in out], dtype=np.float32)
        infos = [o[4] for o in out]
        return obs, rew, done, trunc, infos

    def set_stage(self, stage):
        for c in self.parents:
            c.send(("stage", int(stage)))
        for c in self.parents:
            self._recv(c)

    def close(self):
        for c in self.parents:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()

class SerialVecEnv:
    """单进程向量环境。

    Windows 沙箱会拒绝 mp.Pipe 的命名管道（WinError 5），此时回退到这里：
    语义与 SubprocVecEnv 完全一致，只是顺序 step 各环境。
    """

    def __init__(self, cfg, num_envs, seed=0):
        self.num_envs = int(num_envs)
        self.envs = [MujocoEnv(cfg, seed=seed + 1000 * i) for i in range(self.num_envs)]
        self.obs_dim = None
        self.act_dim = None
        self._ep_ret = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_len = np.zeros(self.num_envs, dtype=np.float64)

    def reset(self):
        obs = []
        for i, env in enumerate(self.envs):
            o, _ = env.reset()
            obs.append(o)
            self._ep_ret[i] = 0.0
            self._ep_len[i] = 0.0
        self.obs_dim = len(obs[0])
        self.act_dim = int(self.envs[0].act_dim)
        return np.stack(obs).astype(np.float32)

    def step(self, actions):
        actions = np.asarray(actions)
        obs, rew, done, trunc, infos = [], [], [], [], []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, d, tr, info = env.step(a)
            self._ep_ret[i] += r
            self._ep_len[i] += 1
            if d or tr:
                info["ep_return"] = float(self._ep_ret[i])
                info["ep_len"] = float(self._ep_len[i])
                info.update(env.task.get_metrics())
                o, _ = env.reset()
                self._ep_ret[i] = 0.0
                self._ep_len[i] = 0.0
            obs.append(o)
            rew.append(r)
            done.append(d)
            trunc.append(tr)
            infos.append(info)
        return (np.stack(obs).astype(np.float32),
                np.array(rew, dtype=np.float32),
                np.array(done, dtype=np.float32),
                np.array(trunc, dtype=np.float32),
                infos)

    def set_stage(self, stage):
        for env in self.envs:
            env.set_stage(int(stage))

    def close(self):
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass
