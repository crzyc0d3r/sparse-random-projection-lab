"""Plot silhouette (and time) versus number of components from one or more result CSVs.

Uses matplotlib when it is installed (log-x PNG); otherwise, or with ``--ascii``,
prints a text chart so the result is still readable in a terminal or a README.

Run: ``python -m srp.plot results/sparse.csv --out results/silhouette.png``
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from srp.experiment import ResultRow, read_csv

LABELS = {"sparse": "SparseRandomProjection", "gaussian": "GaussianRandomProjection", "pca": "PCA"}


def _series(rows: list[ResultRow]) -> tuple[ResultRow | None, dict[str, list[ResultRow]]]:
    baseline = None
    by_method: dict[str, list[ResultRow]] = defaultdict(list)
    for row in rows:
        if row.method == "none":
            baseline = row
        else:
            by_method[row.method].append(row)
    for series in by_method.values():
        series.sort(key=lambda r: r.n_components)
    return baseline, by_method


def ascii_chart(rows: list[ResultRow], width: int = 50) -> str:
    """A horizontal bar chart of silhouette per component count, one block per method."""
    baseline, by_method = _series(rows)
    lines = []
    if baseline is not None:
        lines.append(f"baseline (no projection, k={baseline.n_components}): silhouette {baseline.silhouette:.3f}")
    for method, series in by_method.items():
        lines.append("")
        lines.append(f"{LABELS.get(method, method)}: silhouette vs components (bar = silhouette, 0..1)")
        for row in sorted(series, key=lambda r: -r.n_components):
            filled = int(round(max(0.0, min(1.0, row.silhouette)) * width))
            bar = "#" * filled + "." * (width - filled)
            lines.append(f"  k={row.n_components:>5} |{bar}| {row.silhouette:.3f}  ({row.total_time_s:.2f}s)")
    return "\n".join(lines)


def save_png(rows: list[ResultRow], out: Path, title: str = "K-Means silhouette after projection") -> Path:
    """Two panels: silhouette vs k (log x) and total seconds vs k. Raises ImportError without matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline, by_method = _series(rows)
    fig, (ax_sil, ax_time) = plt.subplots(1, 2, figsize=(11, 4.2))
    for method, series in by_method.items():
        ks = [r.n_components for r in series]
        ax_sil.plot(ks, [r.silhouette for r in series], marker="o", label=LABELS.get(method, method))
        ax_time.plot(ks, [r.total_time_s for r in series], marker="o", label=LABELS.get(method, method))
    if baseline is not None:
        ax_sil.axhline(baseline.silhouette, color="gray", linestyle="--", label=f"no projection ({baseline.silhouette:.3f})")
        ax_time.axhline(baseline.total_time_s, color="gray", linestyle="--", label="no projection")
    for ax, ylabel in ((ax_sil, "silhouette (projected space)"), (ax_time, "projection + K-Means seconds")):
        ax.set_xscale("log")
        ax.set_xlabel("n_components (log scale)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    ax_sil.set_title(title)
    ax_time.set_title("wall time")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot silhouette vs components from result CSVs.")
    parser.add_argument("csv", type=Path, nargs="+", help="CSV file(s) written by srp.experiment / srp.compare_pca")
    parser.add_argument("--out", type=Path, default=Path("results/silhouette.png"))
    parser.add_argument("--ascii", action="store_true", help="print a text chart instead of writing a PNG")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows: list[ResultRow] = []
    for path in args.csv:
        rows.extend(read_csv(path))
    if not args.ascii:
        try:
            out = save_png(rows, args.out)
            print(f"wrote {out}")
            return 0
        except ImportError:
            print("matplotlib is not installed; falling back to the ASCII chart\n")
    print(ascii_chart(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
