# -*- coding: utf-8 -*-
"""Regression tests for basicsr.archs.mittag_leffler.

Run from the project root:

    python tests/test_mittag_leffler.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from mittag_leffler import mittag_leffler_torch  # noqa: E402


def value(beta, x):
    return float(
        mittag_leffler_torch(
            torch.tensor([[[x]]], dtype=torch.float64),
            torch.tensor([beta], dtype=torch.float64),
        )
    )


def test_known_values():
    # High-precision references (mpmath, 120 digits).
    cases = [
        (0.8, 11.6, 0.021051902321445624, 1e-8),
        (0.8, 11.0, 0.022348032232869665, 1e-8),
        (1.3, 20.0, -0.011841120110029620, 1e-8),
        (1.0, 11.6, 0.000009166087736248, 1e-10),
        (0.5, 50.0, 0.011281536265323773, 1e-8),
    ]
    for beta, x, expected, tol in cases:
        got = value(beta, x)
        err = abs(got - expected)
        assert err < tol, f"beta={beta}, x={x}: got {got:.15g}, expected {expected:.15g}, err {err:.3e}"
        print(f"  beta={beta:4.2f} x={x:6.2f}  got={got: .12f}  err={err:.2e}")


def test_beta_one_is_exp():
    x = torch.linspace(0.0, 80.0, 101, dtype=torch.float64).view(1, 1, -1)
    beta = torch.tensor([1.0], dtype=torch.float64)
    got = mittag_leffler_torch(x, beta)
    err = float((got - torch.exp(-x)).abs().max())
    assert err < 1e-6, err
    print(f"  beta=1 vs exp(-x): max err {err:.2e}")


def test_zero_argument():
    for beta in (0.5, 0.8, 1.0, 1.3):
        got = value(beta, 0.0)
        assert abs(got - 1.0) < 1e-12, (beta, got)
    print("  E_beta(0) = 1 for beta = 0.5, 0.8, 1.0, 1.3")


def test_mixed_batch_shape():
    x = torch.tensor(
        [[[0.0, 0.5], [2.0, 11.6]], [[1.0, 5.0], [20.0, 50.0]], [[0.0, 3.0], [10.0, 100.0]]],
        dtype=torch.float64,
    )
    beta = torch.tensor([0.8, 1.0, 1.3], dtype=torch.float64)
    got = mittag_leffler_torch(x, beta)
    assert got.shape == x.shape
    assert torch.isfinite(got).all()
    for b in range(3):
        for i in range(2):
            for j in range(2):
                ref = value(float(beta[b]), float(x[b, i, j]))
                assert abs(float(got[b, i, j]) - ref) < 1e-10
    print("  mixed batch [3,2,2] is finite and matches scalar calls")


def test_grid_is_finite():
    betas = [0.5, 0.8, 0.9, 1.0, 1.1, 1.3]
    xs = [0.0, 1.0, 8.0, 11.6, 20.0, 60.0, 100.0, 200.0]
    x = torch.tensor([[[v]] * len(xs) for v in [0.0] * len(betas)], dtype=torch.float64)
    # Build [B, 1, len(xs)] from the grid.
    x = torch.tensor([[xs]], dtype=torch.float64).expand(len(betas), 1, len(xs)).clone()
    beta = torch.tensor(betas, dtype=torch.float64)
    got = mittag_leffler_torch(x, beta)
    assert torch.isfinite(got).all(), got
    assert float(got.abs().max()) <= 1.0 + 1e-9, float(got.abs().max())
    print("  grid is finite and bounded by 1")


def test_beta_gradient_finite():
    # The model initialises beta at 1; a NaN/None beta gradient would stop
    # training of the order table.
    for beta in (0.8, 0.867, 1.0, 1.3):
        x = torch.tensor([[[0.5, 8.0], [11.6, 20.0]]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([beta], dtype=torch.float64, requires_grad=True)
        y = mittag_leffler_torch(x, b)
        y.sum().backward()
        assert torch.isfinite(x.grad).all(), beta
        assert b.grad is not None and torch.isfinite(b.grad).all(), beta
    x = torch.tensor([[[0.5, 8.0], [11.6, 20.0]]] * 3, dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.8, 1.0, 1.3], dtype=torch.float64, requires_grad=True)
    y = mittag_leffler_torch(x, b)
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(b.grad).all()
    print("  beta/x gradients are finite (including the beta=1 initialisation)")


if __name__ == "__main__":
    print("Mittag-Leffler adaptive evaluator regression tests")
    test_known_values()
    test_beta_one_is_exp()
    test_zero_argument()
    test_mixed_batch_shape()
    test_beta_gradient_finite()
    test_grid_is_finite()
    print("All tests passed.")
