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
                conn.send(("ok", obs))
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
        obs = [self._recv(c) for c in self.parents]
        self.obs_dim = len(obs[0])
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
