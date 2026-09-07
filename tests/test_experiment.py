"""Small, fast versions of the sweep: shapes, score ranges, degradation at very low dims."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.random_projection import SparseRandomProjection

from srp.compare_pca import compare_methods, format_comparison
from srp.data import make_dataset
from srp.experiment import ResultRow, evaluate_projection, read_csv, run_sweep, write_csv
from srp.plot import ascii_chart, save_png

N_SAMPLES, N_FEATURES, CENTERS, SEED = 600, 500, 5, 0


@pytest.fixture(scope="module")
def blobs() -> tuple[np.ndarray, np.ndarray]:
    return make_dataset(N_SAMPLES, N_FEATURES, CENTERS, SEED)


def test_dataset_shape_and_determinism(blobs) -> None:
    X, y = blobs
    assert X.shape == (N_SAMPLES, N_FEATURES)
    assert y.shape == (N_SAMPLES,)
    assert len(np.unique(y)) == CENTERS
    X2, _ = make_dataset(N_SAMPLES, N_FEATURES, CENTERS, SEED)
    assert np.array_equal(X, X2)


def test_projection_shape_and_default_density(blobs) -> None:
    X, _ = blobs
    srp = SparseRandomProjection(n_components=50, random_state=SEED)
    X_proj = srp.fit_transform(X)
    assert X_proj.shape == (N_SAMPLES, 50)
    # default density is 1/sqrt(n_features) (Li et al., 2006)
    assert srp.density_ == pytest.approx(1 / np.sqrt(N_FEATURES))


def test_result_row_values_are_sane(blobs) -> None:
    X, y = blobs
    row = evaluate_projection(X, y, 50, CENTERS, SEED)
    assert row.method == "sparse" and row.n_components == 50
    assert -1.0 < row.silhouette < 1.0
    assert -0.5 <= row.ari <= 1.0
    assert row.projection_time_s >= 0 and row.kmeans_time_s >= 0
    assert row.total_time_s == pytest.approx(row.projection_time_s + row.kmeans_time_s)
    assert 0.0 <= row.dist_mean_rel_err <= row.dist_max_rel_err
    assert 0.0 <= row.dist_within_10pct <= 1.0


def test_sweep_degrades_at_very_low_dimensions(blobs) -> None:
    X, y = blobs
    rows = run_sweep(X, y, [200, 2], CENTERS, SEED)
    by_k = {r.n_components: r for r in rows}
    assert by_k[N_FEATURES].method == "none"
    assert all(-1.0 < r.silhouette < 1.0 for r in rows)
    assert by_k[2].silhouette < by_k[200].silhouette
    assert by_k[2].dist_mean_rel_err > by_k[200].dist_mean_rel_err
    assert abs(by_k[200].silhouette - by_k[N_FEATURES].silhouette) < 0.1  # 200 dims keeps the structure


def test_csv_roundtrip_and_charts(blobs, tmp_path: Path) -> None:
    X, y = blobs
    rows = run_sweep(X, y, [20, 2], CENTERS, SEED)
    csv_path = tmp_path / "out" / "rows.csv"
    write_csv(rows, csv_path)
    back = read_csv(csv_path)
    assert back == rows
    assert all(isinstance(r, ResultRow) for r in back)
    chart = ascii_chart(rows)
    assert "baseline" in chart and "k=    2" in chart and "SparseRandomProjection" in chart
    pytest.importorskip("matplotlib")
    png = save_png(rows, tmp_path / "out" / "plot.png")
    assert png.exists() and png.stat().st_size > 1000


def test_compare_methods_covers_every_method(blobs) -> None:
    X, y = blobs
    rows = compare_methods(X, y, [50, 5], CENTERS, SEED)
    methods = {r.method for r in rows}
    assert methods == {"none", "sparse", "gaussian", "pca"}
    assert sum(r.method == "none" for r in rows) == 1
    table = format_comparison(rows)
    assert "pca" in table and "baseline" in table
    pca50 = next(r for r in rows if r.method == "pca" and r.n_components == 50)
    assert -1.0 < pca50.silhouette < 1.0
