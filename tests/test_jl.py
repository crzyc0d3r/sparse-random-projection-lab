"""Johnson-Lindenstrauss bound and the distance-preservation metric."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.random_projection import SparseRandomProjection

from srp.data import make_dataset
from srp.jl import distance_preservation, jl_min_dim, main


def test_jl_min_dim_grows_as_eps_shrinks() -> None:
    dims = jl_min_dim(3000, [0.5, 0.2, 0.1, 0.05])
    assert dims.shape == (4,)
    assert all(np.diff(dims) > 0)
    # the classic bound is very conservative: eps=0.1 needs more dims than we have
    assert dims[2] > 2000


def test_distance_error_shrinks_with_more_components() -> None:
    X, _ = make_dataset(400, 500, 4, seed=1)
    errors = {}
    for k in (20, 400):
        X_proj = SparseRandomProjection(n_components=k, random_state=1).fit_transform(X)
        errors[k] = distance_preservation(X, X_proj, sample_size=150, seed=1)
    assert errors[400].mean_rel_err < errors[20].mean_rel_err
    assert errors[400].frac_within_eps > errors[20].frac_within_eps
    assert errors[20].n_points == 150 and errors[20].n_pairs == 150 * 149 // 2
    assert 0.0 < errors[400].mean_rel_err < 0.1


def test_identity_projection_has_zero_error() -> None:
    X, _ = make_dataset(100, 30, 3, seed=2)
    report = distance_preservation(X, X.copy(), sample_size=50, seed=2)
    assert report.mean_rel_err == 0.0 and report.max_rel_err == 0.0 and report.frac_within_eps == 1.0
    with pytest.raises(ValueError):
        distance_preservation(X, X[:-1])


def test_cli_runs_on_a_small_problem(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--n-samples", "300", "--n-features", "200", "--components", "100", "10", "--eps", "0.2"]) == 0
    out = capsys.readouterr().out
    assert "JL minimum dimension" in out and "components" in out
