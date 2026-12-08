# -*- coding: utf-8 -*-
"""训练入口（torch / PPO 的 import 全部放在 train() 内部，保证 Windows spawn 安全）。

用法：
    python -m src.train.train_ppo --config configs/cube_grasp.yaml
    python -m src.train.train_ppo --config configs/cube_grasp.yaml --total-steps 200000
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def resolve_stage(stages, frac):
    for i, s in enumerate(stages):
        if frac < float(s.get("frac", 1.0)):
            return i + 1
    return len(stages)


def train(cfg_paths, total_steps=None, num_envs=None, resume=None, tag=None,
          stop_at_step=None):
    import torch  # noqa: F401  (必须在函数内 import)
    from ..algorithms.module import ActorCritic, load_warmstart
    from ..algorithms.ppo import PPO
    from ..algorithms.storage import RolloutBuffer
    from ..utils.config import load_configs, save_yaml
    from ..utils.logger import TrainLogger, aggregate_episodes
    from .vec_env import SerialVecEnv, SubprocVecEnv

    os.chdir(ROOT)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    cfg = load_configs(cfg_paths)
    tcfg = cfg["train"]
    pcfg = cfg["ppo"]
    rcfg = cfg["run"]
    if total_steps is not None:
        tcfg["total_steps"] = int(total_steps)
    if num_envs is not None:
        tcfg["num_envs"] = int(num_envs)

    seed = int(rcfg.get("seed", 823))
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(rcfg.get("torch_threads", 8)))

    out_dir = rcfg.get("out_dir", "runs/run")
    if tag:
        out_dir = os.path.join(out_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    save_yaml(cfg, os.path.join(out_dir, "config.yaml"))

    n_env = int(tcfg["num_envs"])
    rollout = int(tcfg["rollout_steps"])
    total_steps = int(tcfg["total_steps"])
    save_every = int(tcfg.get("save_every_steps", 500000))
    steps_per_iter = n_env * rollout
    # 注意：resume 时总迭代数要以"剩余预算"算，否则会把 total_steps 再跑满一遍
    n_iters = int(np.ceil(total_steps / steps_per_iter))  # 无 resume 时的基准值，resume 后会重算
    stages = list(cfg.get("stages", [])) or [{"name": "single", "frac": 1.0}]

    logger = TrainLogger(out_dir, rcfg.get("name", "run"), extra=cfg)
    print("[train] 环境数 %d, rollout %d, 总步数 %d, 迭代 %d, 设备 cpu" % (n_env, rollout, total_steps, n_iters), flush=True)

    if bool(tcfg.get("subproc", True)):
        try:
            venv = SubprocVecEnv(cfg, n_env, seed=seed)
        except (PermissionError, OSError) as e:
            print("[train] 子进程向量环境不可用（%s），回退单进程 SerialVecEnv" % e, flush=True)
            venv = SerialVecEnv(cfg, n_env, seed=seed)
    else:
        venv = SerialVecEnv(cfg, n_env, seed=seed)
    obs = venv.reset()
    obs_dim = venv.obs_dim
    act_dim = int(venv.act_dim)
    print("[train] obs_dim=%d act_dim=%d" % (obs_dim, act_dim), flush=True)

    model = ActorCritic(
        obs_dim=obs_dim, act_dim=act_dim,
        hidden=tuple(pcfg.get("hidden", [512, 256, 128])),
        log_std_init=pcfg.get("log_std_init", -1.0),
        log_std_min=pcfg.get("log_std_min", -2.3),
        log_std_max=pcfg.get("log_std_max", 0.3),
        priv_start=int(pcfg.get("priv_start", 74)),
        priv_end=int(pcfg.get("priv_end", 84)),
        symmetric=bool(pcfg.get("symmetric", False)),
        hand_start=int(pcfg.get("hand_start", 6)),
        hand_std_gain=float(pcfg.get("hand_std_gain", 1.0)),
    )
    print("[train] actor %d 维 / critic %d 维（symmetric=%s, priv=[%d:%d]）" % (
        model.actor_obs_dim, obs_dim, model.symmetric, model.priv_start, model.priv_end), flush=True)
    if pcfg.get("warmstart"):
        sd = torch.load(pcfg["warmstart"], map_location="cpu")
        sd = sd.get("model", sd)
        load_warmstart(model, sd, priv_start=model.priv_start, priv_end=model.priv_end)
        print("[train] actor 已从 %s 热启动（切掉特权列）" % pcfg["warmstart"], flush=True)

    # init_from：参考配置的"后训练"——从上一阶段 best.pt 全量初始化。
    # 若源 ckpt 是 122/122 对称 actor 而当前是非对称 112，则按列切掉特权段再加载。
    if pcfg.get("init_from"):
        ck = torch.load(pcfg["init_from"], map_location="cpu")
        sd = ck.get("model", ck)
        src_sym = bool(ck.get("symmetric", sd["actor.trunk.0.weight"].shape[1] == obs_dim))
        if src_sym and not model.symmetric:
            load_warmstart(model, sd, priv_start=model.priv_start, priv_end=model.priv_end)
            print("[train] init_from %s：对称 actor -> 非对称 %d 维（切列）" % (
                pcfg["init_from"], model.actor_obs_dim), flush=True)
        else:
            model.load_state_dict(sd, strict=False)
            print("[train] init_from %s：%s 直接加载" % (
                pcfg["init_from"], "对称 122" if src_sym else "非对称"), flush=True)

    # 从 BC 初始化做精调时，探索噪声往往要压小：σ=0.37 在接触任务上会直接把抓握抖散
    if pcfg.get("log_std_reset") is not None:
        with torch.no_grad():
            model.log_std.fill_(float(pcfg["log_std_reset"]))
        print("[train] log_std 强制复位到 %.2f" % float(pcfg["log_std_reset"]), flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=float(pcfg["lr"]))
    ppo = PPO(pcfg, model, opt)
    buf = RolloutBuffer(rollout, n_env, obs_dim, act_dim)
    lr0 = float(pcfg["lr"])
    lr_ratio = float(pcfg.get("lr_final_ratio", 0.1))

    global_step = 0
    start_iter = 0
    if resume:
        ckpt = torch.load(resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        global_step = int(ckpt.get("step", 0))
        # ckpt 里存的是"已完成"的 iter，续训从下一轮开始，避免重跑同一轮
        start_iter = int(ckpt.get("iter", 0)) + 1
        print("[train] 从 %s 恢复 @ step %d" % (resume, global_step), flush=True)
        n_iters = start_iter + int(np.ceil(max(0, total_steps - global_step) / steps_per_iter))
        print("[train] 剩余 %d 步 -> 目标迭代 %d（从 %d 开始）" % (
            max(0, total_steps - global_step), n_iters, start_iter), flush=True)

    cur_stage = -1
    best_score = -1e9
    term_keys = None
    term_acc = {}
    all_eps = []
    t_start = time.time()
    _last_step, _last_wall = global_step, t_start

    for it in range(start_iter, n_iters):
        frac = global_step / max(1, total_steps)
        stage = resolve_stage(stages, frac)
        if stage != cur_stage:
            venv.set_stage(stage)
            cur_stage = stage
            print("[train] 切换到 stage %d (%s) @ %.3f 预算" % (stage, stages[min(stage, len(stages)) - 1].get("name", ""), frac), flush=True)

        lr_now = lr0 * (1.0 - (1.0 - lr_ratio) * min(1.0, frac))
        for g in opt.param_groups:
            g["lr"] = lr_now

        ep_infos = []
        for _ in range(rollout):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                a, logp, val = model.act(obs_t)
            a_np = a.numpy()
            nobs, rew, done, trunc, infos = venv.step(a_np)
            buf.add(obs, a_np, logp.numpy(), val.numpy(), rew, np.maximum(done, trunc))
            obs = nobs
            global_step += n_env

            for info in infos:
                terms = info.get("reward_terms")
                if terms:
                    if term_keys is None:
                        term_keys = list(terms.keys())
                    for k, v in terms.items():
                        term_acc[k] = term_acc.get(k, 0.0) + float(v)
                if "ep_return" in info:
                    ep_infos.append(info)

        with torch.no_grad():
            last_v = model.value(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        ppo.set_last_values(last_v)
        stats = ppo.update(buf)
        buf.reset()

        ep_stats = aggregate_episodes(ep_infos)
        if "spin_deg" in ep_stats:
            ep_stats["spin_score"] = abs(float(ep_stats["spin_deg"])) * (1.0 - float(ep_stats.get("drop", 0.0)))
        all_eps.extend(ep_infos)
        n_term = max(1, rollout * n_env)
        aux = {"stage": stage, "lr": lr_now, "eps_total": len(all_eps)}
        for k, v in term_acc.items():
            aux["r_" + k] = v / n_term
        term_acc = {}
        _now = time.time()
        aux["sps"] = (global_step - _last_step) / max(1e-9, _now - _last_wall)
        _last_step, _last_wall = global_step, _now
        bad = [k for k, v in stats.items()
               if isinstance(v, (int, float)) and not np.isfinite(v)]
        if bad or not np.isfinite(rew).all() or not np.isfinite(obs).all():
            _save(model, opt, global_step, it, out_dir, cfg, name="nan_guard.pt")
            raise RuntimeError("[train] 非有限值 stats=%s rew_ok=%s obs_ok=%s，已保存 nan_guard.pt"
                               % (bad, bool(np.isfinite(rew).all()), bool(np.isfinite(obs).all())))
        logger.log_episodes(ep_infos)
        logger.log_iter(it, global_step, stats, dict(list(ep_stats.items()) + list(aux.items())))
        if stop_at_step is not None and global_step >= int(stop_at_step):
            print("[train] 命中 --stop-at-step=%d（当前 %d），在 iter %d 结束" % (int(stop_at_step), global_step, it), flush=True)
            break


        if it % int(tcfg.get("log_every_iters", 1)) == 0:
            print(logger.summary_line(it, global_step, ep_stats, stats), flush=True)

        # best.pt：train.best_metric 指定时按该指标；否则沿用抓取配方（ever_lift 优先，其次 max_h）
        best_metric = str(tcfg.get("best_metric", "") or "")
        if best_metric:
            score = float(ep_stats.get(best_metric, -1e9))
        else:
            score = 10.0 * float(ep_stats.get("ever_lift", 0.0)) + float(ep_stats.get("max_h", 0.0))
        if ep_infos and score > best_score:
            best_score = score
            _save(model, opt, global_step, it, out_dir, cfg, name="best.pt")

        if save_every > 0 and global_step // save_every != (global_step - steps_per_iter) // save_every:
            _save(model, opt, global_step, it, out_dir, cfg)

    _save(model, opt, global_step, n_iters, out_dir, cfg, name="final.pt")
    venv.close()
    print("[train] 完成，用时 %.1fs，输出目录 %s" % (time.time() - t_start, out_dir), flush=True)
    return out_dir


def _save(model, opt, step, it, out_dir, cfg, name=None):
    import torch
    name = name or ("ckpt_%dk.pt" % int(step // 1000))
    path = os.path.join(out_dir, name)
    meta = {"model": model.state_dict(), "optimizer": opt.state_dict(),
            "step": step, "iter": it, "cfg": cfg,
            # 供 eval/record/续训重建网络：对称 122 与 非对称 112 的权重形状不同
            "symmetric": bool(model.symmetric), "actor_obs_dim": int(model.actor_obs_dim)}
    torch.save(meta, path)
    torch.save(meta, os.path.join(out_dir, "latest.pt"))
    print("[train] checkpoint -> %s" % path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--stop-at-step", type=int, default=None, help="达到该全局步数后正常收尾（用于 L5 pilot 固定停点）")
    args = ap.parse_args()
    train(args.config, total_steps=args.total_steps, num_envs=args.num_envs,
          resume=args.resume, tag=args.tag, stop_at_step=args.stop_at_step)


if __name__ == "__main__":
    main()
