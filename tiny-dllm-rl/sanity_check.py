"""Correctness check: the model must memorise 32 Sudoku puzzles (loss -> 0, all solved).

On CPU this takes about 2 minutes; it should print solved=1.0 by about step 1500.
    python sanity_check.py
"""
import torch

from tiny_dllm.diffusion import mdm_loss, sample
from tiny_dllm.model import Denoiser
from tiny_dllm.tasks import SUDOKU, generate_sudoku, sudoku_reward

torch.manual_seed(0)
data = generate_sudoku(32)
X = torch.stack([a for a, _ in data]); P = torch.stack([b for _, b in data])
model = Denoiser(SUDOKU.vocab_size, 81, 128, 3, 4)
opt = torch.optim.AdamW(model.parameters(), 2e-3)
for step in range(1, 2001):
    loss = mdm_loss(model, X, P)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        model.eval(); gen, _, _ = sample(model, X, P); model.train()
        cell = ((gen == X) & ~P).sum().item() / (~P).sum().item()
        solved = sum(sudoku_reward(g, x, p) for g, x, p in zip(gen, X, P)) / len(X)
        print(f"step {step}  loss {loss.item():.3f}  cell_acc {cell:.3f}  solved {solved:.2f}", flush=True)
