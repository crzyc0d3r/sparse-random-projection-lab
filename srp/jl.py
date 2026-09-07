"""Johnson-Lindenstrauss helpers: the minimum safe dimension and a distance-preservation check.

The JL lemma says that ``n`` points can be embedded into ``k = O(log(n) / eps^2)``
dimensions by a random linear map while distorting every pairwise distance by at
most a factor ``(1 +/- eps)``. scikit-learn's ``johnson_lindenstrauss_min_dim``
evaluates the (conservative) bound; :func:`distance_preservation` measures what a
concrete projection actually did to a sample of pairwise distances.

Run ``python -m srp.jl`` for a small table of both.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.random_projection import SparseRandomProjection, johnson_lindenstrauss_min_dim

from srp.data import make_dataset


@dataclass
class DistanceReport:
    """How well pairwise Euclidean distances survived a projection (on a sample of points)."""

    n_points: int
    n_pairs: int
    mean_rel_err: float
    max_rel_err: float
    frac_within_eps: float
    eps: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def jl_min_dim(n_samples: int, eps: float | list[float]) -> np.ndarray:
    """Minimum number of components guaranteed by the JL bound for ``n_samples`` points."""
    return np.atleast_1d(johnson_lindenstrauss_min_dim(n_samples=n_samples, eps=eps))


def _pairwise_upper(X: np.ndarray) -> np.ndarray:
    """Upper-triangle (i<j) pairwise Euclidean distances, memory-light via the dot-product trick."""
    d = euclidean_distances(X)
    iu = np.triu_indices_from(d, k=1)
    return d[iu]


def distance_preservation(
    X: np.ndarray,
    X_proj: np.ndarray,
    sample_size: int = 300,
    seed: int = 0,
    eps: float = 0.1,
) -> DistanceReport:
    """Compare pairwise distances before/after projection on a random sample of rows.

    ``rel_err = |d_proj - d_orig| / d_orig`` for every pair; the report gives its mean
    and max, plus the fraction of pairs distorted by less than ``eps``.
    """
    if X.shape[0] != X_proj.shape[0]:
        raise ValueError("X and X_proj must have the same number of rows")
    rng = np.random.default_rng(seed)
    n = min(sample_size, X.shape[0])
    idx = rng.choice(X.shape[0], size=n, replace=False)
    d_orig = _pairwise_upper(X[idx])
    d_proj = _pairwise_upper(X_proj[idx])
    nonzero = d_orig > 0
    rel = np.abs(d_proj[nonzero] - d_orig[nonzero]) / d_orig[nonzero]
    return DistanceReport(
        n_points=n,
        n_pairs=int(rel.size),
        mean_rel_err=float(rel.mean()),
        max_rel_err=float(rel.max()),
        frac_within_eps=float((rel < eps).mean()),
        eps=eps,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="JL minimum dimensions and a distance-preservation check.")
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--n-features", type=int, default=2000)
    parser.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5])
    parser.add_argument("--components", type=int, nargs="+", default=[1000, 300, 100, 20])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=300, help="rows used for the pairwise check")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"JL minimum dimension for n_samples={args.n_samples}:")
    for eps, k in zip(args.eps, jl_min_dim(args.n_samples, args.eps)):
        note = "  (more than the original dimensionality!)" if k > args.n_features else ""
        print(f"  eps={eps:<5} -> k >= {int(k):>7}{note}")
    print()
    print("The bound is worst-case; measured distortion on real blobs is far milder:")
    X, _ = make_dataset(args.n_samples, args.n_features, seed=args.seed)
    print(f"  {'components':>10} {'mean_rel_err':>13} {'max_rel_err':>12} {'within_10%':>11}")
    for k in args.components:
        srp = SparseRandomProjection(n_components=k, random_state=args.seed)
        report = distance_preservation(X, srp.fit_transform(X), sample_size=args.sample_size, seed=args.seed)
        print(f"  {k:>10} {report.mean_rel_err:>13.4f} {report.max_rel_err:>12.4f} {report.frac_within_eps:>11.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
