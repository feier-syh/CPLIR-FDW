# -*- coding: utf-8 -*-
"""FDWO spectral operator (partial review extract).

This file contains only the fractional diffusion-wave block
(``FractionalML2D_SD``) from the CPLIR architecture.  It is self-contained
apart from PyTorch and exposes the core operator described in the paper:
DCT -> Mittag-Leffler spectral weighting -> IDCT, with a D=0 bypass.

Input layout: ``[B, C, H, W]``.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Extracted from basicsr/archs/cplir_arch.py (class FractionalML2D_SD).
# ---------------------------------------------------------------------------
class FractionalML2D_SD(nn.Module):
    """
    v15：Mittag-Leffler 时间分数阶扩散-波算子（替换 FractionalHeat2D_SD 的 stretched 核）。

    核:  û(k) = û₀ · E_β( −(D·|k|)^α )   （Caputo 时间分数阶扩散-波方程 ∂_t^β u = −D(−Δ)^{α/2}u
    在 t=1 的精确解；β 为时间导数阶数）

    regime 相图（β 为模态路由的任务坐标）：
      β = 1   → E_1(−x) = e^{−x}，**与 v2 stretched 核逐位等价**（启动点，内点非边界）
      β < 1   → 亚扩散：高频代数拖尾 x^{−1}/Γ(1−β)（弱衰减保尾，CT 去噪方向）
      β > 1   → 扩散-波：核过零振荡（W<0 = 减性反锐化/unsharp，MRI 超分方向）

    与电报方程方案（已废弃）的本质区别：热核是 β 参数空间的**内点**，两个方向
    一阶梯度均非零（∂E_β/∂β|β=1 ≠ 0），无"先增强阻尼才能到振荡区"的盆地拓扑陷阱。

    MoE 结构：每 stage 一张 β 表 [n_mod]（硬路由，mod_idx_holder 逐样本查表；
    modality=None 时取表均值），α/D 保持 stage 共享（v1/v2 既有参数，零新增）。
    新增参数 = 11 stage × 3 模态 = 33 标量；核求值只在 H×W 频率网格上（fp64），
    GFLOPs 与 v2 基本持平。

    β = BETA_LO + (BETA_HI−BETA_LO)·sigmoid(b)，b 初始化 logit((1−LO)/(HI−LO))
    → β=1 精确启动。ML 求值（fp64，仅在频率网格上）：
      x ≥ 12  : 渐近式 S = Σ(−1)^{j+1} x^{−j}/Γ(1−βj)（1/Γ 用反射公式 Γ(βj)sin(πβj)/π
                求值——β=1 处解析为零且梯度有限，规避 lgamma(0)=+inf 的 NaN 梯度）
                + 振荡项（仅 β>1，g=clamp((β−1)/0.1) 门控，鞍点简并区平滑关闭）
                + e^{−x}(1−g)（β→1 极限桥接，保证 β=1 时任意 x 精确等于 e^{−x}）
      8<x<12  : smoothstep 混合（w 在 x≤8 严格为 0，k=0 直流分量 W=1 精确保持）
    """

    BETA_LO = 0.8
    BETA_HI = 1.3      # 渐近式在 β→1.5 深角落误差 ~1e-2；1.3 已覆盖振荡 onset（W<0）
    ALPHA_LO = 0.2
    ALPHA_HI = 1.2

    def __init__(self, dim, alpha_param, d_param, b_param, mod_idx_holder=None, dynamic=False,
                 beta_predict=False):
        super().__init__()
        hidden_dim = dim
        self.hidden_dim = hidden_dim
        self.dynamic = dynamic

        self.dwconv = nn.Conv2d(dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.linear = nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim, bias=True)

        if dynamic:
            # 与 v2 相同的内容自适应调制（零初始化 → 启动 g≡1）
            self.cond = nn.Sequential(
                nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, 2))
            nn.init.zeros_(self.cond[-1].weight)
            nn.init.zeros_(self.cond[-1].bias)

        # label-free 消融：GAP 特征 → MLP 预测 β（替代模态查表，推理无需标签）
        # 输出零初始化 → 启动 sigmoid(0)=0.5 → β=0.8+0.5*0.5=1.05≈1（热核附近）
        if beta_predict:
            self._beta_predict = nn.Sequential(
                nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, 1))
            nn.init.zeros_(self._beta_predict[-1].weight)
            nn.init.zeros_(self._beta_predict[-1].bias)
        else:
            self._beta_predict = None

        object.__setattr__(self, '_alpha_param', alpha_param)
        object.__setattr__(self, '_d_param', d_param)
        # v15：b_param 为 CPLIR 注册的 stage 共享 β 表 [n_mod]（init 使 β=1）
        object.__setattr__(self, '_b_param', b_param)
        object.__setattr__(self, '_mod_idx_holder', mod_idx_holder)

    def _get_alpha(self):
        return self.ALPHA_LO + (self.ALPHA_HI - self.ALPHA_LO) * torch.sigmoid(self._alpha_param)

    def _get_D(self):
        """Return stage diffusion strength, optionally routed by modality.

        A scalar preserves the v15 behavior.  A length-n_mod parameter is used by
        the D-routed variant and is selected with the same hard modality index as
        the beta table.  Missing modality metadata falls back to the mean so that
        the operator remains well-defined for blind probes.
        """
        d = torch.relu(self._d_param)
        if d.numel() == 1:
            return d.reshape(1)
        idx = self._mod_idx_holder.get('idx') if self._mod_idx_holder is not None else None
        if idx is None:
            return d.mean().reshape(1)
        return d[idx]

    def _get_beta(self, B, device, feat_gap=None):
        """逐样本 β [B]。
        - beta_predict（label-free 消融）：GAP 特征 → MLP 预测 β，无需模态标签；
        - 否则按模态硬路由查表；modality=None → 表均值；
        - ml_beta_shared 消融臂（表长 1）：三模态共享同一 β，直接广播。"""
        if getattr(self, '_beta_predict', None) is not None and feat_gap is not None:
            # label-free：从内容特征预测 β（替代模态查表）
            raw = self._beta_predict(feat_gap)              # [B]
            return self.BETA_LO + (self.BETA_HI - self.BETA_LO) * torch.sigmoid(raw)
        beta_tab = self.BETA_LO + (self.BETA_HI - self.BETA_LO) * torch.sigmoid(self._b_param)
        if beta_tab.numel() == 1:
            return beta_tab.reshape(1).expand(B)
        idx = self._mod_idx_holder.get('idx') if self._mod_idx_holder is not None else None
        if idx is None:
            return beta_tab.mean().expand(B)
        return beta_tab[idx]

    @staticmethod
    def get_cos_map(N, device, dtype):
        weight_x = (torch.linspace(0, N - 1, N, device=device, dtype=dtype).view(1, -1) + 0.5) / N
        weight_n = torch.linspace(0, N - 1, N, device=device, dtype=dtype).view(-1, 1)
        weight = torch.cos(weight_n * weight_x * math.pi) * math.sqrt(2 / N)
        weight[0, :] = weight[0, :] / math.sqrt(2)
        return weight

    @staticmethod
    def _mittag_leffler(x, beta):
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

    def forward(self, x):
        B, C, H, W = x.shape
        feat_gap = x.mean(dim=(2, 3)) if self.dynamic else None   # [B, C]

        # 前置投影 + 门控拆分（与 FractionalHeat2D_SD 同构）
        x = self.dwconv(x)
        x = self.linear(x.permute(0, 2, 3, 1).contiguous())
        x, gate = x.chunk(chunks=2, dim=-1)                       # [B, H, W, hidden]

        D = self._get_D()
        if torch.all(D.detach() <= 0):
            # 自剪枝：D=0 → 核恒等（E_β(0)=1）→ 整体旁路（省 GFLOPs）
            y = x
        else:
            # DCT/IDCT 基函数缓存（校验分辨率、设备与 dtype）
            if (H, W) == getattr(self, "_RES_", (0, 0)) and getattr(self, "_COSN_", None) is not None \
                    and self._COSN_.device == x.device and self._COSN_.dtype == x.dtype:
                weight_cosn, weight_cosm = self._COSN_, self._COSM_
            else:
                weight_cosn = self.get_cos_map(H, x.device, x.dtype)
                weight_cosm = self.get_cos_map(W, x.device, x.dtype)
                self._RES_, self._COSN_, self._COSM_ = (H, W), weight_cosn, weight_cosm

            alpha = self._get_alpha()

            weight_n = torch.linspace(0, math.pi, H + 1, device=x.device, dtype=torch.float)[:H].view(-1, 1)
            weight_m = torch.linspace(0, math.pi, W + 1, device=x.device, dtype=torch.float)[:W].view(1, -1)
            k_sq = torch.pow(weight_n, 2) + torch.pow(weight_m, 2)      # [H, W]
            k_mag = torch.sqrt(k_sq + 1e-8)                             # [H, W]

            if self.dynamic:
                # 每样本扩散强度/阶数调制（v2 同款）：g = 1 + tanh(·) ∈ (0, 2)
                g_dyn = 1.0 + torch.tanh(self.cond(feat_gap))           # [B, 2]
                alpha_eff = alpha * g_dyn[:, 0].view(B, 1, 1)
                D_base = D.view(B, 1, 1) if D.numel() == B else D.reshape(1, 1, 1)
                D_eff = D_base * g_dyn[:, 1].view(B, 1, 1)
            else:
                # 静态 α/D 也带上批维：_mittag_leffler 契约是 [B,H,W]（β 逐样本路由需要）
                alpha_eff = alpha.reshape(1, 1, 1).expand(B, 1, 1)
                D_eff = (D.view(B, 1, 1) if D.numel() == B else D.reshape(1, 1, 1)).expand(B, 1, 1)
            xa = torch.pow(D_eff * k_mag + 1e-8, alpha_eff)             # [B, H, W]

            # ML 核（fp64 网格求值 → 回原 dtype）；β 逐样本模态路由或 label-free 预测
            beta = self._get_beta(B, x.device, feat_gap=feat_gap)       # [B]
            weight_exp = self._mittag_leffler(xa.to(torch.float64), beta).to(x.dtype)

            # DCT2D
            N, M = weight_cosn.shape[0], weight_cosm.shape[0]
            y = F.conv1d(x.contiguous().view(B, H, -1), weight_cosn.contiguous().view(N, H, 1))
            y = F.conv1d(y.contiguous().view(-1, W, C), weight_cosm.contiguous().view(M, W, 1))
            y = y.contiguous().view(B, N, M, -1)

            # 分数阶扩散-波频域加权
            y = y * weight_exp.unsqueeze(-1)

            # IDCT2D
            y = F.conv1d(y.contiguous().view(B, N, -1), weight_cosn.t().contiguous().view(H, N, 1))
            y = F.conv1d(y.contiguous().view(-1, M, C), weight_cosm.t().contiguous().view(W, M, 1))
            y = y.contiguous().view(B, H, W, -1)

        y = self.out_norm(y)
        y = y * F.silu(gate)
        y = self.out_linear(y)
        y = y.permute(0, 3, 1, 2).contiguous()
        return y


if __name__ == "__main__":
    dim = 48
    alpha = nn.Parameter(torch.tensor(0.0))
    strength = nn.Parameter(torch.tensor(0.7))
    beta = nn.Parameter(torch.zeros(3))
    holder = {"idx": 0}
    block = FractionalML2D_SD(dim, alpha, strength, beta, holder, dynamic=True)
    x = torch.randn(1, dim, 32, 32)
    with torch.no_grad():
        y = block(x)
    print("input ", tuple(x.shape))
    print("output", tuple(y.shape))
    print("D     ", float(block._get_D().reshape(-1)[0]))
    print("beta  ", float(block._get_beta(1, x.device).reshape(-1)[0]))
