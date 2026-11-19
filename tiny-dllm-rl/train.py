"""Pre-train a tiny masked diffusion model on Sudoku or Countdown.

Examples
    # smoke test, no download needed
    python train.py --task sudoku --synthetic 20000 --steps 300
    # real run on the Kaggle 1M Sudoku CSV, stop early so RL has room to improve
    python train.py --task sudoku --data data/sudoku.csv --limit 500000 --steps 20000 --stop-at-acc 0.4
    python train.py --task countdown --synthetic 200000 --steps 20000 --stop-at-acc 0.4
"""
import argparse
import json
import os
import random
import time

import torch

from tiny_dllm.diffusion import mdm_loss
from tiny_dllm.evaluate import evaluate
from tiny_dllm.model import Denoiser
from tiny_dllm.tasks import TASKS, generate_countdown, generate_sudoku, load_sudoku_csv


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), default="sudoku")
    p.add_argument("--data", help="CSV path (Sudoku). Omit to use --synthetic")
    p.add_argument("--synthetic", type=int, default=20000, help="number of generated examples if no --data")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n-eval", type=int, default=512)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--stop-at-acc", type=float, default=None,
                   help="stop once confidence-decoding accuracy reaches this (leave room for RL)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/pretrain")
    return p.parse_args()


def main():
    a = get_args()
    torch.manual_seed(a.seed); random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    task, reward_fn = TASKS[a.task]

    if a.data:
        data = load_sudoku_csv(a.data, a.limit)
    elif a.task == "sudoku":
        data = generate_sudoku(a.synthetic, seed=a.seed)
    else:
        data = generate_countdown(a.synthetic, seed=a.seed)
    random.shuffle(data)
    test, train = data[: a.n_eval], data[a.n_eval:]
    X = torch.stack([d[0] for d in train]); P = torch.stack([d[1] for d in train])
    Xt = torch.stack([d[0] for d in test]).to(dev); Pt = torch.stack([d[1] for d in test]).to(dev)

    model = Denoiser(task.vocab_size, task.seq_len, a.d_model, a.layers, a.heads).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    os.makedirs(a.out, exist_ok=True)
    print(f"task={a.task} train={len(train)} test={len(test)} params={model.n_params()/1e6:.1f}M device={dev}")

    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, len(X), (a.batch,))
        loss = mdm_loss(model, X[idx].to(dev), P[idx].to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(model, Xt, Pt, reward_fn)
            row = {"step": step, "loss": round(loss.item(), 4), **res, "min": round((time.time() - t0) / 60, 1)}
            log.append(row); print(json.dumps(row))
            torch.save({"model": model.state_dict(), "args": vars(a), "step": step}, f"{a.out}/last.pt")
            if a.stop_at_acc and res["acc_confidence"] >= a.stop_at_acc:
                print(f"reached {res['acc_confidence']:.2f} >= {a.stop_at_acc}, stopping")
                break
    json.dump(log, open(f"{a.out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
