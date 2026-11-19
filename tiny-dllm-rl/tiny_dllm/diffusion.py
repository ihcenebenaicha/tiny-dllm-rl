"""Masked diffusion: training loss, sampling with different unmasking orders, and log-likelihood estimates.

The likelihood estimators are what Experiment 1 compares:
    * elbo_logp(n_masks=1..4)  cheap ELBO estimate, as used by ELBO-based RL methods
    * elbo_logp(n_masks=1000)  high-precision reference
    * d1_logp                  d1's one-step estimate (fully masked answer, randomly masked prompt)
    * path log-prob            exact log-probability of the decoding path actually taken (from `sample`)
"""
import math

import torch
import torch.nn.functional as F

from .tasks import MASK, PAD


def _logits(model, x, prompt_mask):
    logits = model(x, prompt_mask)
    logits[..., MASK] = -1e9  # never predict the mask token
    return logits


def mdm_loss(model, x0, prompt_mask, eps=1e-3):
    """Masked-diffusion ELBO loss (MDLM / LLaDA form): mask each answer token with prob t, weight by 1/t."""
    B, L = x0.shape
    t = torch.rand(B, 1, device=x0.device) * (1 - eps) + eps
    masked = (torch.rand(B, L, device=x0.device) < t) & ~prompt_mask
    xt = torch.where(masked, torch.full_like(x0, MASK), x0)
    logits = _logits(model, xt, prompt_mask)
    nll = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")  # (B, L)
    n_answer = (~prompt_mask).sum(1).clamp(min=1)
    loss = ((nll * masked).sum(1) / t.squeeze(1) / n_answer).mean()
    return loss


@torch.no_grad()
def sample(model, x0, prompt_mask, steps=None, order="confidence", temperature=0.0, generator=None):
    """Generate the answer part. Returns (tokens, path_logp, unmask_order).

    order: "confidence" (unmask the most confident positions first, the usual default),
           "random" (uniformly random positions), or a callable(logits, x, still_masked) -> scores.
    path_logp: exact sum of log p(chosen token) along the decoding path actually taken.
    """
    B, L = x0.shape
    dev = x0.device
    x = torch.where(prompt_mask, x0, torch.full_like(x0, MASK))
    n_ans = int((~prompt_mask).sum(1).max())
    steps = steps or n_ans
    path_logp = torch.zeros(B, device=dev)
    when = torch.full((B, L), -1, dtype=torch.long, device=dev)  # step at which each position was unmasked
    for s in range(steps):
        still = x == MASK
        if not still.any():
            break
        logits = _logits(model, x, prompt_mask)
        logp = F.log_softmax(logits / max(temperature, 1e-6), -1) if temperature > 0 else F.log_softmax(logits, -1)
        if temperature > 0:
            tok = torch.distributions.Categorical(logits=logp).sample()
        else:
            tok = logp.argmax(-1)
        tok_logp = logp.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
        if order == "confidence":
            score = tok_logp.clone()
        elif order == "random":
            score = torch.rand(B, L, device=dev, generator=generator)
        else:
            score = order(logits, x, still)
        score[~still] = -float("inf")
        remaining = still.sum(1)
        k = torch.ceil(remaining.float() / (steps - s)).long()  # spread the remaining tokens over steps left
        ranked = score.argsort(-1, descending=True)
        rank_of = torch.empty_like(ranked); rank_of.scatter_(1, ranked, torch.arange(L, device=dev).expand(B, L))
        pick = (rank_of < k.unsqueeze(1)) & still
        x = torch.where(pick, tok, x)
        path_logp += (tok_logp * pick).sum(1)
        when[pick] = s
    return x, path_logp, when


@torch.no_grad()
def elbo_logp(model, x0, prompt_mask, n_masks=1, eps=1e-3):
    """Monte Carlo ELBO estimate of log p(answer | prompt), averaged over n_masks random masks."""
    B, L = x0.shape
    total = torch.zeros(B, device=x0.device)
    for _ in range(n_masks):
        t = torch.rand(B, 1, device=x0.device) * (1 - eps) + eps
        masked = (torch.rand(B, L, device=x0.device) < t) & ~prompt_mask
        xt = torch.where(masked, torch.full_like(x0, MASK), x0)
        logp = F.log_softmax(_logits(model, xt, prompt_mask), -1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        total += (logp * masked).sum(1) / t.squeeze(1)
    return total / n_masks


@torch.no_grad()
def d1_logp(model, x0, prompt_mask, p_prompt=0.15):
    """d1-style one-step estimate: answer fully masked, prompt tokens randomly masked with p_prompt."""
    B, L = x0.shape
    drop = (torch.rand(B, L, device=x0.device) < p_prompt) & prompt_mask
    xt = torch.where(~prompt_mask | drop, torch.full_like(x0, MASK), x0)
    logp = F.log_softmax(_logits(model, xt, prompt_mask & ~drop), -1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    return (logp * ~prompt_mask).sum(1)
