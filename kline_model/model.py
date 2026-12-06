"""
KLineNet: reads the last 60 daily candles and the last 60 monthly blocks (~5 years), plus market
context, and predicts, for 1 month / 3 months ahead:

- the probability the price is higher (down = 1 - up, so the two always add to 100%)
- the probability the stock's return beats the S&P 500's
- the 10th / 50th / 90th percentile return (in units of the stock's own volatility)
- the log ratio of next-month volatility to past volatility

Each probability logit is built as  logit(its normal odds) + learned adjustment, and both adjustment
layers start at zero. An untrained model therefore predicts exactly the stock's normal odds, and
training only moves away from them where the data supports it.
"""

from __future__ import annotations

import torch
from torch import nn

from kline_model import features as F
from kline_model.bootstrap import NORMAL_CLIP

QUANTILES = (0.1, 0.5, 0.9)


class Block(nn.Module):
    """Pre-norm Transformer block written with plain ops (torch's fused encoder exports to ONNX incorrectly)."""

    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        if d % heads:
            raise ValueError(f"d_model {d} is not divisible by {heads} heads")
        self.h, self.dh = heads, d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.reshape(-1, L, self.h, self.dh).transpose(1, 2)
        k = k.reshape(-1, L, self.h, self.dh).transpose(1, 2)
        v = v.reshape(-1, L, self.h, self.dh).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / (self.dh ** 0.5), dim=-1)
        y = (self.drop(att) @ v).transpose(1, 2).reshape(-1, L, self.h * self.dh)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.ff(self.ln2(x)))


class KLineNet(nn.Module):
    def __init__(self, d_model: int = 64, layers: int = 2, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        n_ch, n_sc, L, H = len(F.CHANNELS), len(F.SCALARS), F.LOOKBACK, len(F.HORIZONS)
        if F.SCALARS[F.RATE_COLS] != F.RATES or len(F.RATES) != 2 * H:
            raise ValueError("SCALARS must start with log_sigma, then up and beat normal odds per horizon")
        self.n_h = H
        self.stem = nn.Sequential(
            nn.Conv1d(n_ch, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.zeros(1, L, d_model))
        self.encoder = nn.Sequential(*[Block(d_model, heads, dropout) for _ in range(layers)], nn.LayerNorm(d_model))
        self.month_stem = nn.Sequential(nn.Linear(len(F.MONTH_CHANNELS), d_model), nn.GELU())
        self.month_pos = nn.Parameter(torch.zeros(1, F.MONTH_LOOKBACK, d_model))
        self.month_encoder = nn.Sequential(*[Block(d_model, heads, dropout) for _ in range(layers)],
                                           nn.LayerNorm(d_model))
        self.scalar_proj = nn.Linear(n_sc, d_model)
        self.trunk = nn.Sequential(
            nn.LayerNorm(5 * d_model),
            nn.Linear(5 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.adjust = nn.Linear(d_model, H)
        self.beat_adjust = nn.Linear(d_model, H)
        self.quant = nn.Linear(d_model, H * len(QUANTILES))
        self.logvol = nn.Linear(d_model, 1)
        for layer in (self.adjust, self.beat_adjust):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _prior(normal_centered: torch.Tensor) -> torch.Tensor:
        p = (normal_centered + 0.5).clamp(NORMAL_CLIP, 1 - NORMAL_CLIP)
        return torch.log(p) - torch.log1p(-p)

    def forward(self, x: torch.Tensor, m: torch.Tensor, s: torch.Tensor):
        """
        x: (B, LOOKBACK, C) daily channels, m: (B, MONTH_LOOKBACK, M) monthly blocks, s: (B, S) scalars.
        Returns up_logit (B, H), beat_logit (B, H), quantiles (B, H, 3) ascending, logvol (B,),
        embedding (B, d).
        """
        z = self.stem(x.transpose(1, 2)).transpose(1, 2) + self.pos
        z = self.encoder(z)
        zm = self.month_encoder(self.month_stem(m) + self.month_pos)
        emb = torch.cat([z[:, -1], z.mean(dim=1), zm[:, -1], zm.mean(dim=1), self.scalar_proj(s)], dim=1)
        hdn = self.trunk(emb)

        H = self.n_h
        up_logit = self._prior(s[:, 1: 1 + H]) + self.adjust(hdn)
        beat_logit = self._prior(s[:, 1 + H: 1 + 2 * H]) + self.beat_adjust(hdn)

        q = self.quant(hdn).view(-1, self.n_h, len(QUANTILES))
        # ascending quantiles: median, then positive gaps below and above
        mid = q[..., 1:2]
        lo = mid - nn.functional.softplus(q[..., 0:1])
        hi = mid + nn.functional.softplus(q[..., 2:3])
        quantiles = torch.cat([lo, mid, hi], dim=-1)
        return up_logit, beat_logit, quantiles, self.logvol(hdn).squeeze(-1), hdn


def pinball(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """pred (B,H,Q), target (B,H), mask (B,H) -> mean quantile loss over known targets."""
    qs = torch.tensor(QUANTILES, device=pred.device).view(1, 1, -1)
    diff = target.unsqueeze(-1) - pred
    loss = torch.maximum(qs * diff, (qs - 1) * diff).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp(min=1)
