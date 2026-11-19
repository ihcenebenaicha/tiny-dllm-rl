"""Tasks as fixed-length token sequences: a prompt part (always visible) and an answer part (to generate).

Vocabulary (shared by all tasks):
    0 PAD, 1 MASK, then task symbols.
Each example is (tokens, prompt_mask): tokens is a LongTensor of length L, prompt_mask is True where the
token is given to the model and never masked.
"""
import csv
import random
from dataclasses import dataclass

import torch

PAD, MASK = 0, 1


@dataclass
class Task:
    name: str
    vocab: list           # symbols after PAD and MASK
    seq_len: int

    @property
    def vocab_size(self):
        return 2 + len(self.vocab)

    def stoi(self, s):
        return 2 + self.vocab.index(s)

    def itos(self, i):
        return {PAD: "_", MASK: "?"}.get(i, self.vocab[i - 2] if i >= 2 else "?")


# ----------------------------------------------------------------------------- Sudoku
SUDOKU = Task("sudoku", vocab=list("123456789"), seq_len=81)


def sudoku_encode(puzzle: str, solution: str):
    """puzzle: 81 chars, '0' or '.' for blanks; solution: 81 digits."""
    toks = torch.tensor([SUDOKU.stoi(c) for c in solution], dtype=torch.long)
    prompt = torch.tensor([c not in "0." for c in puzzle], dtype=torch.bool)
    return toks, prompt


def load_sudoku_csv(path, limit=None):
    """Reads a CSV with columns (quizzes, solutions) [Kaggle 1M] or (puzzle, solution) [Sudoku-Extreme style]."""
    out = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        qcol = next(c for c in cols if c.lower() in ("quizzes", "puzzle", "question", "quiz"))
        scol = next(c for c in cols if c.lower() in ("solutions", "solution", "answer"))
        for row in reader:
            out.append(sudoku_encode(row[qcol].strip(), row[scol].strip()))
            if limit and len(out) >= limit:
                break
    return out


def sudoku_reward(tokens: torch.Tensor, prompt_tokens: torch.Tensor, prompt_mask: torch.Tensor) -> float:
    """1.0 if the grid is a valid Sudoku that keeps the clues, else 0.0."""
    if (tokens < 2).any():
        return 0.0
    if not torch.equal(tokens[prompt_mask], prompt_tokens[prompt_mask]):
        return 0.0
    g = (tokens - 1).view(9, 9)  # digits 1..9
    full = set(range(1, 10))
    for i in range(9):
        if set(g[i].tolist()) != full or set(g[:, i].tolist()) != full:
            return 0.0
    for r in range(0, 9, 3):
        for c in range(0, 9, 3):
            if set(g[r:r + 3, c:c + 3].flatten().tolist()) != full:
                return 0.0
    return 1.0


def generate_sudoku(n, holes=(40, 55), seed=0):
    """Small offline generator for smoke tests (no uniqueness guarantee). Use the Kaggle data for real runs."""
    rng = random.Random(seed)
    base = [[(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)]
    out = []
    for _ in range(n):
        digits = list(range(1, 10)); rng.shuffle(digits)
        bands = list(range(3)); rng.shuffle(bands)
        rows = [b * 3 + r for b in bands for r in rng.sample(range(3), 3)]
        stacks = list(range(3)); rng.shuffle(stacks)
        cols = [s * 3 + c for s in stacks for c in rng.sample(range(3), 3)]
        grid = [[digits[base[r][c] - 1] for c in cols] for r in rows]
        sol = "".join(str(x) for row in grid for x in row)
        k = rng.randint(*holes)
        blanks = set(rng.sample(range(81), k))
        puz = "".join("0" if i in blanks else ch for i, ch in enumerate(sol))
        out.append(sudoku_encode(puz, sol))
    return out


# ----------------------------------------------------------------------------- Countdown
# Sequence: "n1,n2,n3,n4=target|" (prompt) then the expression, right-padded with PAD (answer).
COUNTDOWN = Task("countdown", vocab=list("0123456789+-*/(),=|"), seq_len=48)
CD_PROMPT_LEN = 20


def countdown_encode(nums, target, expr):
    prompt = (",".join(map(str, nums)) + "=" + str(target) + "|").ljust(CD_PROMPT_LEN, ",")[:CD_PROMPT_LEN]
    ans = expr[: COUNTDOWN.seq_len - CD_PROMPT_LEN]
    toks = [COUNTDOWN.stoi(c) for c in prompt] + [COUNTDOWN.stoi(c) for c in ans]
    toks += [PAD] * (COUNTDOWN.seq_len - len(toks))
    pm = [True] * CD_PROMPT_LEN + [False] * (COUNTDOWN.seq_len - CD_PROMPT_LEN)
    return torch.tensor(toks), torch.tensor(pm)


def countdown_decode(tokens):
    s = "".join(COUNTDOWN.itos(int(t)) for t in tokens)
    head, expr = s[:CD_PROMPT_LEN], s[CD_PROMPT_LEN:].replace("_", "")
    nums_s, target_s = head.split("|")[0].split("=")
    return [int(x) for x in nums_s.split(",") if x], int(target_s), expr


def countdown_reward(tokens, prompt_tokens=None, prompt_mask=None) -> float:
    """1.0 if the expression uses each given number exactly once and equals the target."""
    try:
        nums, target, expr = countdown_decode(tokens)
        if not expr or any(c not in "0123456789+-*/()" for c in expr):
            return 0.0
        used = sorted(int(x) for x in "".join(c if c.isdigit() else " " for c in expr).split())
        if used != sorted(nums):
            return 0.0
        return 1.0 if abs(eval(expr, {"__builtins__": {}}) - target) < 1e-6 else 0.0
    except Exception:
        return 0.0


def generate_countdown(n, k=(3, 4), seed=0):
    """Random solvable instances: build an expression first, its value is the target."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        nums = [rng.randint(1, 99) for _ in range(rng.randint(*k))]
        expr = str(nums[0])
        for x in nums[1:]:
            op = rng.choice("+-*/")
            cand = f"({expr}){op}{x}" if op in "*/" and any(o in expr for o in "+-") else f"{expr}{op}{x}"
            val = eval(cand)
            if val != int(val) or val <= 0 or val > 999:
                op = "+"; cand = f"{expr}+{x}"
            expr = cand
        target = int(eval(expr))
        shuffled = nums[:]; rng.shuffle(shuffled)
        out.append(countdown_encode(shuffled, target, expr))
    return out


TASKS = {"sudoku": (SUDOKU, sudoku_reward), "countdown": (COUNTDOWN, countdown_reward)}
