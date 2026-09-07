"""Fairness comparison: sparse random projection vs Gaussian random projection vs PCA.

Same dataset, same component counts, same K-Means; one CSV with a ``method``
column so that ``srp.plot`` can draw the three curves together.

Run: ``python -m srp.compare_pca --out results/compare.csv``
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from srp.data import make_dataset
from srp.experiment import METHODS, ResultRow, run_sweep, write_csv

DEFAULT_COMPONENTS = [1000, 500, 200, 100, 50, 20, 10, 5, 2]


def compare_methods(
    X, y, components: list[int], n_clusters: int, seed: int, methods: tuple[str, ...] = METHODS, verbose: bool = False
) -> list[ResultRow]:
    """Baseline once, then every method over the same component counts."""
    rows = run_sweep(X, y, [], n_clusters, seed, include_baseline=True)
    for method in methods:
        rows.extend(run_sweep(X, y, components, n_clusters, seed, method=method, include_baseline=False))
        if verbose:
            print(f"  finished {method}")
    return rows


def format_comparison(rows: list[ResultRow]) -> str:
    """Side-by-side table: silhouette and total seconds per method, one line per k."""
    by_k: dict[int, dict[str, ResultRow]] = defaultdict(dict)
    baseline = None
    for row in rows:
        if row.method == "none":
            baseline = row
        else:
            by_k[row.n_components][row.method] = row
    methods = [m for m in METHODS if any(m in v for v in by_k.values())]
    head = f"{'k':>5} | " + " | ".join(f"{m:^21}" for m in methods)
    sub = f"{'':>5} | " + " | ".join(f"{'silhouette':>10} {'secs':>6}    " for _ in methods)
    lines = [head, sub, "-" * len(head)]
    for k in sorted(by_k, reverse=True):
        cells = []
        for m in methods:
            row = by_k[k].get(m)
            cells.append(f"{row.silhouette:>10.3f} {row.total_time_s:>6.2f}    " if row else f"{'-':>10} {'-':>6}    ")
        lines.append(f"{k:>5} | " + " | ".join(cells))
    if baseline is not None:
        lines.append(f"baseline (no projection): silhouette {baseline.silhouette:.3f}, {baseline.total_time_s:.2f}s")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare sparse RP, Gaussian RP and PCA before K-Means.")
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--n-features", type=int, default=2000)
    parser.add_argument("--centers", type=int, default=8)
    parser.add_argument("--components", type=int, nargs="+", default=DEFAULT_COMPONENTS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/compare.csv"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    X, y = make_dataset(args.n_samples, args.n_features, args.centers, args.seed)
    print(f"dataset: {X.shape[0]} x {X.shape[1]}, {args.centers} centers, seed={args.seed}")
    rows = compare_methods(X, y, args.components, args.centers, args.seed, tuple(args.methods), verbose=True)
    print()
    print(format_comparison(rows))
    write_csv(rows, args.out)
    print(f"\nwrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
