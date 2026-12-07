#!/usr/bin/env python3
"""Minimal smoke test for the partial FDWO review release."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from fdwo_spectral_operator import FractionalML2D_SD
from mittag_leffler import mittag_leffler_torch


def main():
    # 1) Evaluator sanity check: E_1(-x) = exp(-x)
    x = torch.linspace(0.0, 10.0, 128, dtype=torch.float64).view(1, 1, -1)
    beta = torch.tensor([1.0], dtype=torch.float64)
    err = float((mittag_leffler_torch(x, beta) - torch.exp(-x)).abs().max())
    print(f"E_1(-x) max abs error: {err:.3e}")

    # 2) One FDWO block with a learned (alpha, D, beta) triple
    dim = 48
    alpha = nn.Parameter(torch.tensor(0.0))
    strength = nn.Parameter(torch.tensor(0.7))
    beta_tab = nn.Parameter(torch.zeros(3))
    holder = {"idx": 0}
    block = FractionalML2D_SD(dim, alpha, strength, beta_tab, holder, dynamic=True)
    x = torch.randn(1, dim, 32, 32)
    with torch.no_grad():
        y = block(x)
    print("input :", tuple(x.shape))
    print("output:", tuple(y.shape))
    print("D     :", float(block._get_D().reshape(-1)[0]))
    print("beta  :", float(block._get_beta(1, x.device).reshape(-1)[0]))


if __name__ == "__main__":
    main()
