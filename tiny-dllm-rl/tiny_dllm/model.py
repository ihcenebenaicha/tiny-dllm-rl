"""A small bidirectional transformer denoiser for masked diffusion.

Following MDLM / LLaDA, the denoiser is not conditioned on the diffusion time: the number of mask tokens
already tells it how noisy the input is.
"""
import torch
import torch.nn as nn


class Denoiser(nn.Module):
    def __init__(self, vocab_size, seq_len, d_model=384, n_layers=6, n_heads=6, dropout=0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        self.prompt_flag = nn.Embedding(2, d_model)  # tells the model which tokens are given
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x, prompt_mask):
        h = self.tok(x) + self.pos[:, : x.size(1)] + self.prompt_flag(prompt_mask.long())
        return self.head(self.norm(self.encoder(h)))  # (B, L, V) logits

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
