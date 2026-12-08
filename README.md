# CPLIR-FDW: partial code release for review

This repository contains a **partial** code release for the manuscript
*Modality-Aware All-in-One Medical Image Restoration with Fractional
Diffusion-Wave Spectral Priors* (under review).  It is intended to let
reviewers inspect the core spectral operator, the Mittag-Leffler evaluator,
and the training configurations.  It is **not** the full training or
evaluation pipeline.

## Contents

| Path | What it is |
|---|---|
| `code/fdwo_spectral_operator.py` | Self-contained FDWO block (`FractionalML2D_SD`), including the `D=0` bypass. |
| `code/mittag_leffler.py` | PyTorch evaluator for `E_beta(-x)` (series + asymptotic branches, float64). |
| `code/mittag_leffler_stable.py` | NumPy integral evaluator for `0 < beta < 0.8`, used for numerical validation. |
| `configs/cplir_all_in_one.yml` | All-in-one training config. |
| `configs/cplir_ts_ct.yml` | Task-specific CT training config. |
| `examples/quickstart.py` | Minimal evaluator check and one FDWO forward pass. |
| `tests/test_mittag_leffler.py` | Regression tests, including the `beta=0.8, x=11.6` case. |

Dataset paths in the configs are placeholders (`/path/to/MedicalData`).

## Quick start

```bash
python -m pip install -r requirements.txt
python examples/quickstart.py
python code/mittag_leffler_stable.py   # optional numerical self-test
```

The evaluator uses the adaptive two-branch scheme in `code/mittag_leffler.py`; `tests/test_mittag_leffler.py` checks the known `beta=0.8, x=11.6` value (`0.0210519`). The FDWO block expects `[B, C, H, W]`.  When the learned strength is zero,
`D=0` makes the spectral branch the identity and the implementation returns
the projected features directly, which is the self-pruning behavior described
in the paper.

## Scope

This is a review-stage partial release.  The full training/evaluation code
and the release-ready package will be prepared separately.  For questions,
please contact the repository owner (`@feier-syh`).
