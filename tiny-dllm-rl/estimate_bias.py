"""Experiment 1 (first version): how far are cheap log-likelihood estimates from a high-precision reference?

For sampled completions it compares
    * ELBO with k random masks (k = 1, 2, 4, 16, ...)
    * d1's one-step estimate
against an ELBO averaged over --ref-masks masks, and reports
    * mean absolute error and standard deviation of the error
    * pair-flip rate: share of completion pairs whose likelihood ORDER is reversed by the cheap estimate,
      a first proxy for "the update points the wrong way".

    python estimate_bias.py --ckpt runs/pretrain/last.pt --n 256 --ref-masks 1000
"""
import argparse
import json

import torch

from tiny_dllm.diffusion import d1_logp, elbo_logp, sample
from tiny_dllm.model import Denoiser
from tiny_dllm.tasks import TASKS, generate_countdown, generate_sudoku, load_sudoku_csv


def flip_rate(est, ref):
    i, j = torch.triu_indices(len(ref), len(ref), 1)
    return ((est[i] - est[j]).sign() != (ref[i] - ref[j]).sign()).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default=None)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--ref-masks", type=int, default=1000)
    p.add_argument("--ks", default="1,2,4,16,64")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev)
    ta = ck["args"]
    task, _ = TASKS[ta["task"]]
    model = Denoiser(task.vocab_size, task.seq_len, ta["d_model"], ta["layers"], ta["heads"]).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    if a.data:
        data = load_sudoku_csv(a.data, a.n)
    elif ta["task"] == "sudoku":
        data = generate_sudoku(a.n, seed=10_000 + a.seed)
    else:
        data = generate_countdown(a.n, seed=10_000 + a.seed)
    X = torch.stack([d[0] for d in data]).to(dev); P = torch.stack([d[1] for d in data]).to(dev)

    # completions from the model itself (as in on-policy RL)
    Y, path, _ = sample(model, X, P, order="confidence", temperature=a.temperature)
    ref = elbo_logp(model, Y, P, n_masks=a.ref_masks)
    res = {"n": a.n, "ref_masks": a.ref_masks, "estimators": {}}
    ests = {f"elbo_k{k}": elbo_logp(model, Y, P, n_masks=int(k)) for k in a.ks.split(",")}
    ests["d1_one_step"] = d1_logp(model, Y, P)
    ests["decoding_path"] = path
    for name, e in ests.items():
        err = e - ref
        res["estimators"][name] = {"mean_abs_err": round(err.abs().mean().item(), 3),
                                   "err_std": round(err.std().item(), 3),
                                   "pair_flip_rate": round(flip_rate(e, ref), 4)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
