"""Check why the scaled error of plain FP64 grows with phi.

For the 256 entries of C = A B that the DGEMM benchmark samples (N = 8000,
seed 20261006), sum the products a_ik * b_kj one by one in the natural order and
from the smallest magnitude up, and compare with the exact dot product.

Usage (about 2 GB of RAM):
    python3 scripts/check_error_growth.py
"""

from __future__ import annotations

import math

import numpy as np

N = 8000
SEED = 20261006
SAMPLES = 256
PHIS = (0.0, 0.5, 1.0, 2.0, 4.0)
UNIT_ROUNDOFF = 2.0**-53
SPLITTER = 134217729.0  # 2**27 + 1 (Veltkamp splitting)


def make_matrix(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    """Same as make_matrix() in src/benchmark_dgemm.py of the main repository."""
    a = rng.random((n, n)) - 0.5
    if phi != 0.0:
        a *= np.exp(phi * rng.standard_normal((n, n)))
    return a


def two_product(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dekker's error-free product: x * y = p + e."""
    p = x * y
    c = SPLITTER * x
    xh = c - (c - x)
    xl = x - xh
    c = SPLITTER * y
    yh = c - (c - y)
    yl = y - yh
    return p, ((xh * yh - p) + xh * yl + xl * yh) + xl * yl


def check(phi: float) -> None:
    rng = np.random.default_rng([SEED, N, int(round(phi * 1000))])
    a, b = make_matrix(rng, N, phi), make_matrix(rng, N, phi)
    sample = np.random.default_rng([SEED, N, 7])
    rows, cols = sample.integers(0, N, SAMPLES), sample.integers(0, N, SAMPLES)

    natural, ascending, relative, ratio, effective = [], [], [], [], []
    for i, j in zip(rows, cols):
        p, e = two_product(a[i], b[:, j])
        mag = np.abs(p)
        scale = mag.sum()  # (|A||B|)_ij
        exact = math.fsum(np.concatenate([p, e]).tolist())
        err = abs(np.cumsum(p)[-1] - exact)  # cumsum adds one by one
        natural.append(err / scale / UNIT_ROUNDOFF)
        ascending.append(abs(np.cumsum(p[np.argsort(mag)])[-1] - exact) / scale / UNIT_ROUNDOFF)
        relative.append(err / abs(exact))
        ratio.append(abs(exact) / scale)
        effective.append(scale**2 / (mag**2).sum())
    print(
        f"phi={phi:g} max scaled error: natural order {max(natural):.2f} u, small to large {max(ascending):.2f} u | "
        f"medians: relative error {np.median(relative):.1e}, |c|/(|A||B|) {np.median(ratio):.3f}, "
        f"effective number of terms {np.median(effective):.0f}",
        flush=True,
    )


if __name__ == "__main__":
    for value in PHIS:
        check(value)
