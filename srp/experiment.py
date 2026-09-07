"""Sweep the number of projected components and measure clustering quality, time and distortion.

For each component count the script projects the data (sparse random projection by
default), runs K-Means, and records the silhouette score in the projected space,
the wall time of projection and clustering, the adjusted Rand index against the
true blob labels, and a Johnson-Lindenstrauss-style distance-preservation metric.

Run: ``python -m srp.experiment --out results/sparse.csv``
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from srp.data import make_dataset
from srp.jl import distance_preservation

DEFAULT_COMPONENTS = [2000, 1500, 1000, 750, 500, 300, 200, 100, 50, 20, 10, 5, 2]
METHODS = ("sparse", "gaussian", "pca")


@dataclass
class ResultRow:
    """One point of the sweep (``method == "none"`` is the unprojected baseline)."""

    method: str
    n_components: int
    silhouette: float
    ari: float
    projection_time_s: float
    kmeans_time_s: float
    total_time_s: float
    dist_mean_rel_err: float
    dist_max_rel_err: float
    dist_within_10pct: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def make_projector(method: str, n_components: int, seed: int):
    """Build the reducer for ``method`` (``sparse``, ``gaussian`` or ``pca``)."""
    if method == "sparse":
        return SparseRandomProjection(n_components=n_components, random_state=seed)
    if method == "gaussian":
        return GaussianRandomProjection(n_components=n_components, random_state=seed)
    if method == "pca":
        return PCA(n_components=n_components, random_state=seed, svd_solver="auto")
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def cluster_and_score(X: np.ndarray, y: np.ndarray, n_clusters: int, seed: int) -> tuple[float, float, float]:
    """K-Means on ``X``; returns (silhouette, ARI vs y, seconds)."""
    start = time.perf_counter()
    labels = KMeans(n_clusters=n_clusters, n_init=3, random_state=seed).fit_predict(X)
    elapsed = time.perf_counter() - start
    return float(silhouette_score(X, labels)), float(adjusted_rand_score(y, labels)), elapsed


def evaluate_baseline(X: np.ndarray, y: np.ndarray, n_clusters: int, seed: int) -> ResultRow:
    """K-Means on the original data; the reference point for the sweep."""
    sil, ari, secs = cluster_and_score(X, y, n_clusters, seed)
    return ResultRow("none", X.shape[1], sil, ari, 0.0, secs, secs, 0.0, 0.0, 1.0)


def evaluate_projection(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int,
    n_clusters: int,
    seed: int,
    method: str = "sparse",
    sample_size: int = 300,
) -> ResultRow:
    """Project to ``n_components``, cluster, and measure quality/time/distortion."""
    start = time.perf_counter()
    X_proj = make_projector(method, n_components, seed).fit_transform(X)
    proj_secs = time.perf_counter() - start
    sil, ari, km_secs = cluster_and_score(X_proj, y, n_clusters, seed)
    report = distance_preservation(X, X_proj, sample_size=sample_size, seed=seed)
    return ResultRow(
        method=method,
        n_components=n_components,
        silhouette=sil,
        ari=ari,
        projection_time_s=proj_secs,
        kmeans_time_s=km_secs,
        total_time_s=proj_secs + km_secs,
        dist_mean_rel_err=report.mean_rel_err,
        dist_max_rel_err=report.max_rel_err,
        dist_within_10pct=report.frac_within_eps,
    )


def run_sweep(
    X: np.ndarray,
    y: np.ndarray,
    components: Iterable[int],
    n_clusters: int,
    seed: int,
    method: str = "sparse",
    include_baseline: bool = True,
    verbose: bool = False,
) -> list[ResultRow]:
    """Baseline (optional) followed by one row per component count (capped at n_features)."""
    rows: list[ResultRow] = []
    if include_baseline:
        rows.append(evaluate_baseline(X, y, n_clusters, seed))
        if verbose:
            print(format_row(rows[-1]))
    for k in components:
        k = min(int(k), X.shape[1])
        if method == "pca":
            k = min(k, X.shape[0])
        rows.append(evaluate_projection(X, y, k, n_clusters, seed, method=method))
        if verbose:
            print(format_row(rows[-1]))
    return rows


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

HEADER = f"{'method':<9} {'k':>5} {'silhouette':>10} {'ARI':>6} {'proj_s':>7} {'kmeans_s':>8} {'dist_err':>8} {'in10%':>6}"


def format_row(row: ResultRow) -> str:
    return (
        f"{row.method:<9} {row.n_components:>5} {row.silhouette:>10.3f} {row.ari:>6.3f} "
        f"{row.projection_time_s:>7.2f} {row.kmeans_time_s:>8.2f} {row.dist_mean_rel_err:>8.4f} "
        f"{row.dist_within_10pct:>6.2f}"
    )


def write_csv(rows: list[ResultRow], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(ResultRow)])
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


_CONVERTERS = {"str": str, "int": int, "float": float}


def read_csv(path: Path) -> list[ResultRow]:
    """Read rows written by :func:`write_csv` back into typed :class:`ResultRow` objects."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = []
        for record in csv.DictReader(handle):
            typed = {f.name: _CONVERTERS[str(f.type)](record[f.name]) for f in fields(ResultRow)}
            rows.append(ResultRow(**typed))
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sparse random projection + K-Means sweep.")
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--n-features", type=int, default=2000)
    parser.add_argument("--centers", type=int, default=8)
    parser.add_argument("--components", type=int, nargs="+", default=DEFAULT_COMPONENTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=METHODS, default="sparse")
    parser.add_argument("--out", type=Path, default=Path("results/sparse.csv"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    X, y = make_dataset(args.n_samples, args.n_features, args.centers, args.seed)
    print(f"dataset: {X.shape[0]} samples x {X.shape[1]} features, {args.centers} centers, seed={args.seed}")
    print(f"method: {args.method} random projection" if args.method != "pca" else "method: PCA")
    print(HEADER)
    rows = run_sweep(X, y, args.components, args.centers, args.seed, method=args.method, verbose=True)
    write_csv(rows, args.out)
    print(f"\nwrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
