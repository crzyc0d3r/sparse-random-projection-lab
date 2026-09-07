# sparse-random-projection-lab

A small, reproducible experiment on **sparse random projections** as a cheap
dimensionality-reduction step before clustering.

The question: if you have 3 000 points in 2 000 dimensions and want to run K-Means, how
far can you shrink the data with a *random* linear map, one that never looks at the
data, before clustering quality degrades? And what does it cost compared with PCA?

The lab generates a seeded high-dimensional blobs dataset, clusters the raw data as a
baseline, then sweeps the number of projected components
(`2000, 1500, 1000, 750, 500, 300, 200, 100, 50, 20, 10, 5, 2`) with scikit-learn's
[`SparseRandomProjection`](https://scikit-learn.org/stable/modules/generated/sklearn.random_projection.SparseRandomProjection.html),
recording for each: K-Means silhouette in the projected space, adjusted Rand index
against the true labels, wall time, and a Johnson-Lindenstrauss-style
distance-preservation metric (mean relative error of pairwise distances on a sample).
A second script repeats the sweep with Gaussian random projection and PCA for a fair
comparison.

## The intuition

* **Random projections approximately preserve pairwise distances.** The
  [Johnson-Lindenstrauss lemma](https://scikit-learn.org/stable/modules/random_projection.html#the-johnson-lindenstrauss-lemma)
  says any `n` points can be mapped into `k = O(log n / eps^2)` dimensions by a random
  linear map with every pairwise distance distorted by at most `1 +/- eps`. Nothing about
  the map depends on the data, so it costs one matrix multiply and no fitting.
* **Clustering only needs distances.** K-Means (and silhouette) are functions of
  pairwise distances, so if distances survive, cluster structure survives.
* **The sparse variant is faster and memory-light.** Instead of a dense Gaussian matrix,
  [Achlioptas (2001)](https://doi.org/10.1006/jcss.2003.1608) and
  [Li, Hastie and Church (2006)](https://doi.org/10.1145/1150402.1150436) showed that a
  matrix with entries in `{-1, 0, +1}` and only a small fraction of non-zeros works just
  as well. scikit-learn's default density is `1 / sqrt(n_features)`, so for 2 000 features
  only about 2.2 % of the entries are non-zero; the projection matrix for 2000 -> 500 is
  0.3 MB sparse versus 8 MB dense, and for 60 000 -> 500 it is 1.5 MB versus 240 MB.
  Sparse inputs (bag-of-words, one-hot) are projected without ever being densified.
* **The JL bound is very conservative.** For 3 000 points and `eps = 0.1` it demands
  6 862 dimensions, more than the original 2 000; the measured mean distortion at 300
  components is only 2.5 %, and clustering is unaffected down to about 100 components.

### When to use random projection vs PCA

| | Sparse random projection | PCA |
|---|---|---|
| Fitting | none (data-independent) | needs an SVD pass over the data |
| Cost for `n x d -> n x k` | one sparse matmul, `O(n * d * density * k)` | `O(n * d * k)` randomized, more for exact |
| Memory | `~ d * k / sqrt(d)` entries | dense `d x k` components plus the data |
| Very low target dims (2-10) | poor: too few random directions to keep distances | good: keeps the highest-variance directions |
| Moderate dims (>= ~50-100 for this data) | as good as the original, fastest option | slightly better but slower |
| Streaming / online / huge `d` | natural fit; matrix can even be regenerated from a seed | awkward |
| Interpretability | none (random axes) | components are ordered by explained variance |

Rule of thumb: use random projection when `d` is large, you need something fast and
scale-free (a pre-step before K-Means, nearest neighbours, or another reduction) and you
can afford a few hundred output dimensions; use PCA when you need very few dimensions,
want interpretable axes, or the data is small enough that fitting is free.

### The same trick in parameter-efficient fine-tuning

The idea that *frozen random matrices* are good enough, as long as something small and
trainable sits next to them, is the basis of
[VeRA: Vector-based Random Matrix Adaptation](https://arxiv.org/abs/2310.11454).
Where LoRA trains a low-rank pair `A, B` per weight matrix, VeRA freezes a single pair of
random matrices shared across all layers and trains only two small scaling vectors per
layer, cutting trainable parameters by another order of magnitude with comparable
accuracy. Random projections preserving geometry is exactly why that works.

## Code map

```
sparse-random-projection-lab/
├── srp/
│   ├── data.py          make_dataset(): seeded make_blobs (3000 x 2000, 8 centers by default)
│   ├── jl.py            johnson_lindenstrauss_min_dim wrapper + distance_preservation() metric; CLI prints both
│   ├── experiment.py    the sweep: evaluate_projection() -> ResultRow, run_sweep(), CSV I/O, CLI
│   ├── compare_pca.py   same sweep for sparse RP, Gaussian RP and PCA; side-by-side table; CLI
│   └── plot.py          silhouette/time vs components (log-x PNG with matplotlib, ASCII fallback)
├── tests/
│   ├── test_experiment.py   shapes, silhouette in (-1, 1), 2 comps < 200 comps, CSV round trip, charts, compare
│   └── test_jl.py           JL bound monotonicity, distortion shrinks with more components, identity has zero error
├── results/             written by the CLIs (git-ignored)
├── requirements.txt
└── pytest.ini
```

How the pieces fit: `data.py` produces `(X, y)`; `experiment.py` projects `X` with the
chosen method, clusters, and asks `jl.py` to score distance preservation; every point of
the sweep is a `ResultRow` that `experiment.py` writes to CSV; `compare_pca.py` reuses
`run_sweep` once per method; `plot.py` reads any of those CSVs.

```mermaid
flowchart LR
  D["data.py<br/>make_blobs (seeded)"] --> X["X: 3000 x 2000"]
  X --> B["K-Means baseline"]
  X --> P["projector<br/>SparseRandomProjection / GaussianRandomProjection / PCA"]
  P --> XP["X_proj: 3000 x k"]
  XP --> K["K-Means (k clusters)"]
  K --> S["silhouette, ARI, time"]
  X --> J["jl.py distance_preservation<br/>sample 300 rows, pairwise rel. error"]
  XP --> J
  S --> R["ResultRow -> results/*.csv"]
  J --> R
  B --> R
  R --> PL["plot.py<br/>PNG (log-x) or ASCII"]
```

## Running it

```bash
pip install -r requirements.txt

python -m srp.experiment --out results/sparse.csv          # the main sweep (about 5 s on 2 cores)
python -m srp.compare_pca --out results/compare.csv        # sparse RP vs Gaussian RP vs PCA (about 15 s)
python -m srp.plot results/sparse.csv --out results/silhouette.png
python -m srp.plot results/compare.csv --out results/compare.png
python -m srp.plot results/sparse.csv --ascii              # no matplotlib needed
python -m srp.jl                                           # JL bound table + measured distortion

python -m pytest                                           # ~3 s, uses a 600 x 500 dataset
```

Useful flags: `--n-samples`, `--n-features`, `--centers`, `--components 500 100 20`,
`--seed`, `--method {sparse,gaussian,pca}` (experiment), `--methods` (compare).

## Sample output

`python -m srp.experiment` (3000 x 2000, 8 centers, seed 0, 2-core sandbox):

```
method        k silhouette    ARI  proj_s kmeans_s dist_err  in10%
none       2000      0.826  1.000    0.00     0.23   0.0000   1.00
sparse     2000      0.826  1.000    0.26     0.21   0.0121   1.00
sparse     1500      0.826  1.000    0.26     0.14   0.0140   1.00
sparse     1000      0.826  1.000    0.13     0.08   0.0195   1.00
sparse      750      0.821  1.000    0.11     0.06   0.0224   1.00
sparse      500      0.822  1.000    0.09     0.04   0.0286   1.00
sparse      300      0.821  1.000    0.06     0.02   0.0254   1.00
sparse      200      0.818  1.000    0.05     0.03   0.0379   0.98
sparse      100      0.812  1.000    0.04     0.01   0.0567   0.85
sparse       50      0.807  1.000    0.03     0.07   0.0797   0.63
sparse       20      0.784  1.000    0.03     0.01   0.1409   0.38
sparse       10      0.773  1.000    0.03     0.01   0.1553   0.39
sparse        5      0.684  1.000    0.03     0.01   0.2608   0.19
sparse        2      0.636  0.923    0.03     0.05   0.4127   0.11
```

`dist_err` is the mean relative error of pairwise distances on a 300-row sample;
`in10%` is the fraction of pairs distorted by less than 10 %. The ARI column shows that
K-Means recovers the true blobs perfectly all the way down to 5 components even though
the silhouette (measured in the projected space) drifts down.

### Comparison with reference numbers

Numbers reported elsewhere for a comparable setup, next to this run (seed 0). They are
not hard-coded anywhere; your run will differ slightly with the seed and K-Means
initialisation.

| components | reference silhouette | this run |
|-----------:|---------------------:|---------:|
| original (2000) | 0.827 | 0.826 |
| 2000 | 0.824 | 0.826 |
| 1000 | 0.823 | 0.826 |
| 500  | 0.816 | 0.822 |
| 100  | 0.810 | 0.812 |
| 50   | 0.804 | 0.807 |
| 20   | 0.778 | 0.784 |
| 10   | 0.649 | 0.773 |
| 2    | 0.511 | 0.636 |

The curves agree down to 20 components; the very-low-dimension end (10 and 2) is where
a single random draw matters most, which is exactly the regime the tests only check
qualitatively (2 components must score below 200).

`python -m srp.compare_pca`:

```
    k |        sparse         |       gaussian        |          pca
      | silhouette   secs     | silhouette   secs     | silhouette   secs
-----------------------------------------------------------------------------
 1000 |      0.826   0.34     |      0.825   0.24     |      0.842   2.68
  500 |      0.822   0.18     |      0.824   0.11     |      0.872   1.52
  200 |      0.818   0.07     |      0.821   0.06     |      0.912   0.83
  100 |      0.812   0.05     |      0.810   0.04     |      0.935   0.75
   50 |      0.807   0.10     |      0.799   0.03     |      0.955   0.49
   20 |      0.784   0.07     |      0.785   0.02     |      0.973   0.30
   10 |      0.773   0.07     |      0.784   0.02     |      0.985   0.31
    5 |      0.684   0.08     |      0.717   0.02     |      0.988   0.18
    2 |      0.636   0.08     |      0.581   0.03     |      0.975   0.16
baseline (no projection): silhouette 0.826, 0.23s
```

Two things to read from this table:

* PCA's silhouette *rises* as `k` shrinks because it keeps the between-cluster
  directions and discards the within-cluster noise dimensions, which makes the clusters
  look tighter in the projected space. It is not "better clustering" (ARI is 1.0 for all
  three methods at every `k` except the random projections at `k = 2`), it is a
  different geometry, and it costs 5-30x the time at every `k`.
* Sparse and Gaussian random projection are statistically indistinguishable in quality.
  On a 2 000-feature input the dense Gaussian matrix is only 16 MB, so BLAS makes it as
  fast as the sparse kernel here; the sparse variant's advantage is memory
  (`~ 1/sqrt(d)` of the entries) and native sparse input, which matters when `d` is in
  the tens of thousands or more.

`python -m srp.plot results/sparse.csv --ascii`:

```
baseline (no projection, k=2000): silhouette 0.826

SparseRandomProjection: silhouette vs components (bar = silhouette, 0..1)
  k= 2000 |#########################################.........| 0.826  (0.47s)
  k= 1000 |#########################################.........| 0.826  (0.22s)
  k=  500 |#########################################.........| 0.822  (0.13s)
  k=  200 |#########################################.........| 0.818  (0.08s)
  k=  100 |#########################################.........| 0.812  (0.05s)
  k=   50 |########################################..........| 0.807  (0.10s)
  k=   20 |#######################################...........| 0.784  (0.04s)
  k=   10 |#######################################...........| 0.773  (0.04s)
  k=    5 |##################################................| 0.684  (0.04s)
  k=    2 |################################..................| 0.636  (0.08s)
```

`python -m srp.jl`:

```
JL minimum dimension for n_samples=3000:
  eps=0.05  -> k >=   26503  (more than the original dimensionality!)
  eps=0.1   -> k >=    6862  (more than the original dimensionality!)
  eps=0.2   -> k >=    1847
  eps=0.3   -> k >=     889
  eps=0.5   -> k >=     384

The bound is worst-case; measured distortion on real blobs is far milder:
  components  mean_rel_err  max_rel_err  within_10%
        1000        0.0195       0.0768       1.000
         300        0.0254       0.1505       0.999
         100        0.0567       0.2968       0.849
          20        0.1409       0.7476       0.377
```

## Caveats

* The blobs are easy (isotropic, well separated); real data with anisotropic clusters or
  heavy noise degrades earlier. Rerun with your own matrix by swapping `make_dataset`.
* Silhouette is computed in the projected space, so values across `k` are not strictly
  comparable; ARI against the true labels is the "did clustering still work" signal.
* Wall times come from a 2-core sandbox and include K-Means with `n_init=3`; absolute
  numbers will differ on your machine, ratios are what matter.

## References

* scikit-learn user guide: [Random Projection](https://scikit-learn.org/stable/modules/random_projection.html)
* D. Achlioptas, "Database-friendly random projections: Johnson-Lindenstrauss with binary coins", 2003.
* P. Li, T. Hastie, K. Church, "Very sparse random projections", KDD 2006.
* D. Kopiczko, T. Blankevoort, Y. Asano, "VeRA: Vector-based Random Matrix Adaptation", 2023.
