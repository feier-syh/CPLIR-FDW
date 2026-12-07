# -*- coding: utf-8 -*-
"""Stable NumPy evaluator for E_beta(-x), 0 < beta < 1.

This is the cancellation-free integral representation used to validate the
beta < 0.8 region, where the 64-term series of the network evaluator loses
precision.  It is copied from the paper's analysis code (E45_ml_fix.py).

Reference identities used by the self-test:
  E_{1/2}(-x) = exp(x^2) erfc(x)
  E_beta(0)   = 1
"""
import math
import numpy as np

__all__ = ["ml_integral", "build_table", "MLTable", "USE_HP_BELOW"]

USE_HP_BELOW = 0.8

# quadrature nodes in u = beta*ln(r)
_U_MAX = 220.0
_U_STEP = 0.01


def _nodes():
    return np.arange(-_U_MAX, _U_MAX + 1e-12, _U_STEP)


def ml_integral(x, beta, u=None):
    """E_beta(-x) for 0 < beta < 1, x >= 0.  Vectorised over x (numpy)."""
    if u is None:
        u = _nodes()
    b = float(beta)
    c = math.cos(b * math.pi)
    x = np.asarray(x, dtype=np.float64)
    # numerical floor: below this the series and the integral both give 1 to fp64
    xs = np.maximum(x, 1e-300)
    t = np.power(xs, 1.0 / b)                       # t = x**(1/b)
    eu = np.exp(u)                                  # [U]
    A = eu / (eu * eu + 2.0 * c * eu + 1.0)         # [U], even in u
    # exp(-t e^{u/b}); stable: log then exp
    arg = np.exp(u / b)
    E = np.exp(-np.outer(t.ravel(), arg))           # [N, U]
    val = (E * A).sum(axis=1) * (_U_STEP * math.sin(b * math.pi) / (math.pi * b))
    return val.reshape(x.shape)


class MLTable:
    """Interpolated E_beta(-x) table in log-x, built from ml_integral."""

    def __init__(self, beta, x_lo=1e-8, x_hi=1e3, step=0.002, u=None):
        self.beta = float(beta)
        ln_lo, ln_hi = math.log(x_lo), math.log(x_hi)
        self.ln_x = np.arange(ln_lo, ln_hi + 1e-12, step)
        nodes = np.exp(self.ln_x)
        # chunk to bound peak memory: [chunk, U]
        vals = np.empty_like(nodes)
        step_n = max(1, int(4_000_000 / (len(u) if u is not None else len(_nodes()))))
        uu = u if u is not None else _nodes()
        for i in range(0, len(nodes), step_n):
            vals[i:i + step_n] = ml_integral(nodes[i:i + step_n], self.beta, uu)
        self.val = vals
        self.step = step
        self.ln_lo = ln_lo

    def __call__(self, x):
        """Piecewise-linear interpolation in ln x; x -> 0 maps to 1."""
        x = np.asarray(x, dtype=np.float64)
        lnx = np.log(np.maximum(x, np.exp(self.ln_lo)))
        z = (lnx - self.ln_lo) / self.step
        z = np.clip(z, 0.0, len(self.val) - 1.0000001)
        i0 = np.floor(z).astype(np.int64)
        w = z - i0
        return (1.0 - w) * self.val[i0] + w * self.val[i0 + 1]


def build_table(beta, **kw):
    return MLTable(beta, **kw)


# ------------------------------------------------------------------ validate
if __name__ == "__main__":
    from mpmath import mp, mpf, gamma, nsum, inf
    mp.dps = 40

    def ml_ref(xs, beta):
        b = mpf(beta)
        return np.array([
            float(nsum(lambda j: mpf(-float(v)) ** j / gamma(b * j + 1),
                       [0, inf], tol=mpf("1e-32")))
            for v in np.ravel(np.asarray(xs, dtype=float))
        ]).reshape(np.asarray(xs).shape)

    print(f"{'beta':>6s} {'x_max':>7s} {'err_direct':>12s} {'err_table':>12s}")
    worst_d = worst_t = 0.0
    for beta in (0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.79):
        xs = np.array([1e-6, 1e-3, 0.05, 0.3, 0.7, 1.0, 2.0, 3.5, 5.0,
                       6.5, 7.0, 7.5, 8.0, 10.0, 15.0, 25.0])
        ref = ml_ref(xs, beta)
        direct = ml_integral(xs, beta)
        tbl = MLTable(beta)
        via_t = tbl(xs)
        ed = float(np.max(np.abs(direct - ref)))
        et = float(np.max(np.abs(via_t - ref)))
        worst_d = max(worst_d, ed)
        worst_t = max(worst_t, et)
        print(f"{beta:6.2f} {xs.max():7.1f} {ed:12.3e} {et:12.3e}")

    print()
    # analytic identities
    from scipy.special import erfc
    xs = np.array([0.05, 0.3, 1.0, 2.0, 5.0, 10.0, 20.0])
    exact = np.exp(xs ** 2) * erfc(xs)          # E_{1/2}(-x) = e^{x^2} erfc(x)
    got = ml_integral(xs, 0.5)
    print("beta=0.5 vs e^{x^2}erfc(x):  max abs err = %.3e" % np.max(np.abs(got - exact)))
    # E_beta(0) = 1 and monotonicity / positivity spot checks
    for beta in (0.6, 0.7):
        v = ml_integral(np.array([0.0, 1e-8, 1.0]), beta)
        print(f"  beta={beta}: W(0)={v[0]:.6f} (>0.999 expected), W(1e-8)={v[1]:.6f}, W(1)={v[2]:.6f}")
    print()
    print("WORST: direct=%.3e  table=%.3e" % (worst_d, worst_t))
    print("network evaluator for comparison, beta=0.7: x=7.5 -> -1.1418 (WRONG), x=8 -> -72.4 (WRONG)")
