"""Plot how the parameter phi spreads the element magnitudes of the test matrix.

Rebuilds the matrix A of the DGEMM benchmark (src/benchmark_dgemm.py in the main
repository, seed 20261006) with NumPy only, prints the statistics quoted on the
wiki page, and writes images/test_matrix_magnitude.png.

Usage (about 1.5 GB of RAM at N = 8000):
    python3 scripts/plot_test_matrix.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

N = 8000
SEED = 20261006
PHIS = (0.0, 0.5, 1.0, 2.0, 4.0)
BINS = np.linspace(-8.0, 10.0, 181)
X_RANGE = (-7.0, 7.0)

# Same palette as the other figures of the project (src/analyze_results.py).
SERIES = "#2a78d6"
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
OUTPUT = Path(__file__).resolve().parent.parent / "images" / "test_matrix_magnitude.png"


def make_a(n: int, phi: float, seed: int) -> np.ndarray:
    """Build A exactly as make_inputs() / make_matrix() of the benchmark do."""
    rng = np.random.default_rng([seed, n, int(round(phi * 1000))])
    a = rng.random((n, n)) - 0.5
    if phi != 0.0:
        a *= np.exp(phi * rng.standard_normal((n, n)))
    return a


def summarize(phi: float) -> dict:
    """Return the histogram and the statistics of log10|a_ij| for one phi."""
    mag = np.abs(make_a(N, phi, SEED))
    row_bits = np.log2(mag.max(axis=1) / np.median(mag, axis=1))
    digits = np.log10(mag, out=mag)
    low, median, high = np.percentile(digits, [2.5, 50.0, 97.5])
    hist, _ = np.histogram(digits, bins=BINS)
    return {
        "phi": phi,
        "density": hist / digits.size / np.diff(BINS),
        "std": float(digits.std()),
        "low": float(low),
        "median": float(median),
        "high": float(high),
        "row_bits": float(np.median(row_bits)),
    }


def plot(rows: list[dict]) -> None:
    """Draw one histogram per phi on a shared axis."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(len(rows), 1, figsize=(8.0, 7.2), sharex=True, sharey=True, facecolor=SURFACE)
    peak = max(r["density"].max() for r in rows)
    label_box = {"facecolor": SURFACE, "edgecolor": "none", "pad": 2}
    for ax, r in zip(axes, rows):
        ax.set_facecolor(SURFACE)
        ax.stairs(r["density"], BINS, fill=True, color=SERIES)
        y = peak * 1.12
        ax.plot([r["low"], r["high"]], [y, y], color=TEXT_PRIMARY, linewidth=2, marker="|", markersize=8)
        ax.text(X_RANGE[0] + 0.15, peak * 0.95, f"$\\phi$ = {r['phi']:g}", color=TEXT_PRIMARY, fontsize=12, va="center", bbox=label_box)
        ax.text(
            X_RANGE[1] - 0.15, peak * 0.95, f"95% of elements:\n{r['high'] - r['low']:.1f} digits wide",
            color=TEXT_SECONDARY, fontsize=9.5, ha="right", va="center", bbox=label_box,
        )
        ax.set_ylim(0, peak * 1.3)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=TEXT_SECONDARY)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[-1].set_xlim(*X_RANGE)
    axes[-1].set_xticks(range(-6, 7, 2), [f"$10^{{{k}}}$" for k in range(-6, 7, 2)])
    axes[-1].set_xlabel("magnitude of an element $|a_{ij}|$ (log scale)", color=TEXT_PRIMARY)
    fig.suptitle("A larger $\\phi$ spreads the elements over more digits", x=0.02, ha="left", color=TEXT_PRIMARY, fontsize=13)
    fig.text(
        0.98, 0.008, f"Matrix A of the DGEMM benchmark, N = {N}, seed {SEED}", color=TEXT_SECONDARY, fontsize=7.5, ha="right",
    )
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(OUTPUT, dpi=130, facecolor=SURFACE, metadata={"Software": None})


def main() -> None:
    rows = [summarize(phi) for phi in PHIS]
    for r in rows:
        theory = np.sqrt(1.0 + r["phi"] ** 2) / np.log(10.0)
        print(
            f"phi={r['phi']:g} std={r['std']:.3f} (theory {theory:.3f}) "
            f"p2.5={10 ** r['low']:.2g} median={10 ** r['median']:.2g} p97.5={10 ** r['high']:.2g} "
            f"width={r['high'] - r['low']:.2f} digits row_max/median={r['row_bits']:.1f} bits"
        )
    plot(rows)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
