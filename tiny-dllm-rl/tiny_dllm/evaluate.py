import torch

from .diffusion import sample


@torch.no_grad()
def evaluate(model, X, P, reward_fn, orders=("confidence", "random"), batch=256, steps=None):
    """Per order: acc_<order> = share of fully solved problems (mean reward),
    cell_<order> = share of answer tokens equal to the reference (useful early in training)."""
    model.eval()
    out = {}
    for order in orders:
        rewards, correct, total = [], 0, 0
        for i in range(0, len(X), batch):
            x, p = X[i:i + batch], P[i:i + batch]
            gen, _, _ = sample(model, x, p, steps=steps, order=order)
            rewards += [reward_fn(g.cpu(), xx.cpu(), pp.cpu()) for g, xx, pp in zip(gen, x, p)]
            correct += ((gen == x) & ~p).sum().item(); total += (~p).sum().item()
        out[f"acc_{order}"] = round(sum(rewards) / len(rewards), 4)
        out[f"cell_{order}"] = round(correct / max(total, 1), 4)
    model.train()
    return out
