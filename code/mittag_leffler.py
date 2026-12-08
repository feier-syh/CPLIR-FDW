# -*- coding: utf-8 -*-
"""Adaptive fp64 evaluator for the Mittag-Leffler kernel E_beta(-x).

This implements the two-branch scheme described in Section 3.3.4:

* series branch for ``x <= x_s(beta)``, with
  ``x_s(beta) = [ln(tau / eps)] ** beta``, ``tau = 1e-7``,
  ``eps = 2.22e-16``, accumulating until ``|t_j| < eps`` or ``j = 400``;
* asymptotic branch for ``x > x_s(beta)``, with optimal truncation
  (smallest non-zero term, ``M <= 60``);
* cancellation-free integral representation for ``beta < 0.8`` and
  ``x > x_s(beta)``.

The implementation is vectorised over ``[B, H, W]``.  It is deliberately
independent of the network code so that it can be unit-tested directly.
"""
import math

import torch

EPS = 2.22e-16
TAU = 1e-7
X_SWITCH_BASE = math.log(TAU / EPS)   # 19.925...
MAX_SERIES = 400
FAST_SERIES = 96
SERIES_CHUNK = 64
MAX_ASYM = 60
INT_U = 80.0
INT_N = 8001

__all__ = ["mittag_leffler_torch", "reciprocal_gamma"]


def reciprocal_gamma(z):
    """1 / Gamma(z) for real z, with 0 at the poles.

    ``torch.lgamma`` returns log|Gamma(z)|; for negative non-integer z the
    sign of Gamma alternates between the poles.  At a pole ``lgamma`` is
    infinite and the returned value is zero.
    """
    abs_inv = torch.exp(-torch.lgamma(z))
    floor = torch.floor(z)
    odd = torch.remainder(floor, 2.0) != 0
    sign = torch.where((z < 0) & odd, -torch.ones_like(z), torch.ones_like(z))
    return sign * abs_inv


def _series_branch(x, beta, xs):
    """Series branch with the paper's stopping rule (up to 400 terms).

    The first 96 terms are evaluated in one vectorised tensor.  At the
    admissible range this already meets the 1.1e-6 accuracy bound; if the
    96th term is still above eps, further 64-term chunks are appended until
    the stopping rule or the 400-term cap is reached.
    """
    x_use = torch.minimum(x, xs)
    logx = torch.log(x_use.clamp_min(torch.finfo(torch.float64).tiny))

    def terms(start, stop):
        j = torch.arange(start, stop, dtype=torch.float64, device=x.device).view(1, 1, 1, -1)
        logterm = j * logx.unsqueeze(-1) - torch.lgamma(beta.unsqueeze(-1) * j + 1.0)
        term = torch.exp(logterm)
        return term * torch.where(
            (j.long() % 2) == 0, torch.ones_like(term), -torch.ones_like(term)
        )

    first = terms(0, FAST_SERIES)
    total = first.sum(dim=-1)
    active = (x <= xs) & (first[..., -1].abs() >= EPS)

    for start in range(FAST_SERIES, MAX_SERIES, SERIES_CHUNK):
        if not bool(active.any()):
            break
        term = terms(start, min(start + SERIES_CHUNK, MAX_SERIES))
        total = total + term.sum(dim=-1)
        active = active & (term.abs() >= EPS).any(dim=-1)
    return total


def _asymptotic_branch(x, beta, xs):
    """Asymptotic branch with optimal truncation (smallest non-zero term)."""
    x_use = torch.maximum(x, xs)
    invx = 1.0 / x_use
    j = torch.arange(1, MAX_ASYM + 1, dtype=torch.float64, device=x.device).view(1, 1, 1, -1)
    power = invx.unsqueeze(-1) ** j
    invg = reciprocal_gamma(1.0 - beta.unsqueeze(-1) * j)
    signs = torch.where((j.long() % 2) == 0, torch.ones_like(j), -torch.ones_like(j))
    terms = signs * (-power) * invg
    sums = torch.cumsum(terms, dim=-1)

    # Gamma poles produce exact zeros; ignore them when choosing the
    # optimal truncation point.
    abs_terms = terms.abs()
    valid = torch.where(abs_terms > 0, abs_terms, torch.full_like(abs_terms, float("inf")))
    idx = valid.argmin(dim=-1)
    best = torch.gather(sums, -1, idx.unsqueeze(-1)).squeeze(-1)

    # Oscillatory contribution for 1 < beta < 2.
    xb = x_use ** (1.0 / beta)
    osc = (2.0 / beta) * torch.exp(xb * torch.cos(math.pi / beta)) \
        * torch.cos(xb * torch.sin(math.pi / beta))
    return best + torch.where(beta > 1.0, osc, torch.zeros_like(osc))


def _integral_branch(x, beta):
    """Cancellation-free integral representation for beta < 0.8.

    E_beta(-x) = (sin(beta*pi)/(pi*beta)) *
                 integral A(u) exp(-x^(1/beta) e^(u/beta)) du
    with A(u) = e^u / (e^(2u) + 2 cos(beta*pi) e^u + 1).
    """
    u = torch.linspace(-INT_U, INT_U, INT_N, dtype=x.dtype, device=x.device)
    du = (2.0 * INT_U) / (INT_N - 1)
    out = torch.empty_like(x)
    for b in range(x.shape[0]):
        bb = beta[b, 0, 0]
        t = x[b] ** (1.0 / bb)
        eu = torch.exp(u)
        c = math.cos(math.pi * bb)
        a = eu / (eu * eu + 2.0 * c * eu + 1.0)
        e = torch.exp(-t.unsqueeze(-1) * torch.exp(u / bb))
        out[b] = math.sin(math.pi * bb) / (math.pi * bb) * (e * a).sum(dim=-1) * du
    return out


def mittag_leffler_torch(x, beta):
    """Evaluate E_beta(-x) in fp64.

    Parameters
    ----------
    x : torch.Tensor
        Non-negative arguments with shape ``[B, H, W]``.
    beta : torch.Tensor
        Orders with shape ``[B]`` or ``[B, 1, 1]``.
    """
    x = x.to(torch.float64)
    if beta.numel() == 1:
        beta = beta.reshape(1).expand(x.shape[0])
    beta = beta.reshape(-1).to(torch.float64).view(-1, 1, 1)
    xs = X_SWITCH_BASE ** beta

    series_mask = x <= xs
    asym_mask = (~series_mask) & (beta >= 0.8)
    int_mask = (~series_mask) & (beta < 0.8)
    out = torch.empty_like(x)

    if bool(series_mask.any()):
        out = torch.where(series_mask, _series_branch(x, beta, xs), out)
    if bool(asym_mask.any()):
        out = torch.where(asym_mask, _asymptotic_branch(x, beta, xs), out)
    if bool(int_mask.any()):
        out = torch.where(int_mask, _integral_branch(x, beta), out)

    # beta = 1 has the exact closed form exp(-x); this also avoids the
    # gamma poles at integer 1 - beta*j.
    is_one = torch.isclose(beta, torch.ones_like(beta), atol=1e-12, rtol=0.0)
    out = torch.where(is_one, torch.exp(-x), out)
    return out
