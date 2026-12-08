# -*- coding: utf-8 -*-
"""bc_train：用 bc_collect.py 采的成功示范做 actor 行为克隆，产出可 --resume 的 ckpt。"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch

from src.utils.config import load_configs
from src.algorithms.module import ActorCritic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default=".tmp/bc_demos.npz")
    ap.add_argument("--config", nargs="+", default=["configs/cube_grasp.yaml"])
    ap.add_argument("--out", default="runs/cube_grasp_z1_hand2/bc1/init.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    cfg = load_configs(args.config)
    d = np.load(args.demos)
    X = torch.as_tensor(d["obs"], dtype=torch.float32)
    Y = torch.as_tensor(d["act"], dtype=torch.float32)
    pcfg = cfg["ppo"]
    model = ActorCritic(obs_dim=X.shape[1], act_dim=Y.shape[1],
                        hidden=tuple(pcfg.get("hidden", [512, 256, 128])),
                        log_std_init=float(pcfg.get("log_std_init", -1.0)),
                        log_std_min=float(pcfg.get("log_std_min", -2.3)),
                        log_std_max=float(pcfg.get("log_std_max", 0.3)),
                        symmetric=False)
    opt = torch.optim.Adam(model.actor.parameters(), lr=args.lr)
    n = len(X)
    print("demos %d  actor_in %d" % (n, model.actor_obs_dim), flush=True)
    t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            pred = model.actor(model.actor_input(X[idx]))
            loss = ((pred - Y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(idx)
        if ep % 25 == 0 or ep == args.epochs - 1:
            print("ep %3d mse %.5f  (%.1fs)" % (ep, tot / n, time.time() - t0), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": {}, "step": 0, "iter": 0,
                "cfg": cfg, "symmetric": False, "actor_obs_dim": model.actor_obs_dim},
               args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
