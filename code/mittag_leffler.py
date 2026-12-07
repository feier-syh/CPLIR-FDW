# -*- coding: utf-8 -*-
"""PyTorch evaluator for the Mittag-Leffler kernel E_beta(-x).

This is the evaluator used by the FDWO operator in the paper.  It combines
a 64-term series branch (accurate for x <= 8) with an asymptotic branch
(x >= 12) and a smoothstep blend in between.  Inputs are float64.

``x`` has shape ``[B, H, W]`` and ``beta`` has shape ``[B]``.
"""
import math

import torch


def mittag_leffler_torch(x, beta):
    """E_β(−x)，x ≥ 0 [B,H,W] fp64，β [B] → [B,H,W] fp64。

    级数/渐近拼接（见类 docstring）；β=1 时任意 x 精确返回 exp(−x) 量级
    （级数截断误差 <1e-12），保证与 v2 核的等价启动。
    """
    B, H, W = x.shape
    beta = beta.view(B, 1, 1).to(torch.float64)

    # ---- 级数支路（x ≤ 8 精确）----
    js = torch.arange(64, device=x.device, dtype=torch.float64).view(1, 1, 1, -1)
    # log 系数：−lgamma(βj+1)，[B,1,1,64]
    logcof = -torch.lgamma(beta.unsqueeze(-1) * js + 1.0)
    powers = (-x).unsqueeze(-1) ** js                     # [B,H,W,64]
    series = (powers * logcof.exp()).sum(dim=-1)          # [B,H,W]

    # ---- 渐近支路（x ≥ 12；中间混合）----
    xa = x.clamp(min=8.0)   # 防 x→0 时 x^{−j} 奇异（x≤8 处混合权重严格为 0，该值被丢弃）
    ja = torch.arange(1, 9, device=x.device, dtype=torch.float64).view(1, 1, 1, -1)
    bj = beta.unsqueeze(-1) * ja                          # [B,1,1,8]
    # 1/Γ(1−βj) 的反射公式求值：Γ(βj)·sin(πβj)/π（β=1 处为 0 且梯度有限）
    inv_gamma = torch.lgamma(bj).exp() * torch.sin(math.pi * bj) / math.pi
    xinv = xa.unsqueeze(-1) ** (-ja)                      # [B,H,W,8]
    signs = (-1.0) ** (ja + 1.0)
    S_asym = (xinv * inv_gamma * signs).sum(dim=-1)

    # 振荡项（仅 β>1；g 门控鞍点简并区）+ β→1 桥接项
    g = ((beta - 1.0) / 0.1).clamp(0.0, 1.0)              # [B,1,1]
    xb = xa ** (1.0 / beta)
    T_osc = g * (2.0 / beta) * xa ** ((1.0 - beta) / beta) \
        * torch.exp(xb * torch.cos(math.pi / beta)) \
        * torch.cos(xb * torch.sin(math.pi / beta) + math.pi * (1.0 - beta) / beta)
    asym = S_asym + T_osc + torch.exp(-xa) * (1.0 - g)

    # ---- smoothstep 混合：x≤8 严格取级数（w=0），x≥12 严格取渐近 ----
    w = ((x - 8.0) / 4.0).clamp(0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    return (1.0 - w) * series + w * asym


if __name__ == "__main__":
    x = torch.linspace(0.0, 20.0, 200, dtype=torch.float64).view(1, 1, -1)
    beta = torch.tensor([1.0], dtype=torch.float64)
    got = mittag_leffler_torch(x, beta)
    ref = torch.exp(-x)
    print("E_1(-x) max abs error vs exp(-x):", float((got - ref).abs().max()))
    print("E_1(0) =", float(got[0, 0, 0]))
