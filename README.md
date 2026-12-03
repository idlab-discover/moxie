# moxie

A pure-Mojo port of scikit-learn. Learning and prediction run natively in Mojo
on dense NuMojo arrays. Python, scikit-learn and NumPy are used only to
validate the port. Module layout, class names, constructor defaults, learned
`_` attributes and fit/predict/transform behaviour follow scikit-learn at
revision `4358542a1bd39af2e7e1cbace8b9fed067473c5b` (local `../scikit-learn`).

```mojo
from moxie.linear_model import Ridge
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

def main() raises:
    var model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    _ = model.fit(X, y)
    var prediction = model.predict(X_test)
```

## Checking changes

During fast iteration the [verification notebooks](notebooks/README.md) are the
only check. Each notebook replays an official scikit-learn example next to the
same scenario in Moxie and records parity with justified tolerances.

```sh
git submodule update --init        # Mojo 1.2 dependencies in third_party/
pixi install --locked              # Mojo 1.2.0, MAX 26.7.0, Python tooling
pixi run notebooks linear_model    # one family (or a notebook path); no argument runs all
pixi run notebooks-lab             # browse interactively
```

## Layout

| Path | Contents |
| --- | --- |
| `src/moxie/` | Shared base, metrics, utils, vendored `_linalg`/`_optimize`, and the families developed in the root |
| `families/<family>/` | Families not yet moved into `src/moxie/`: `src/`, `algorithms/*/src`, `shared/*/src` engines, tests, examples |
| `DEPENDENCIES.json` | Which file provides each `moxie.*` module and each package's exports |
| `third_party/` | Git submodules: NuMojo v0.12.0, numax v0.3.1, balsa v0.2.1, mojo-snappy v0.2.1 |
| `notebooks/` | scikit-learn gallery replays with parity checks; `_support/` holds the harness |
| `examples/`, `tests/` | Mojo examples and native tests (tests are not run in this phase) |
| `LICENSES/` | Notices for ported algorithms and reference code |

The notebook harness merges `src/moxie` and `families/*` into one namespace
under `builds/deps`. It precompiles the `third_party/` packages into
`builds/pkgs/*.mojoc`. To compile a program by hand after a notebook run:

```sh
pixi run mojo build -I builds/pkgs -I builds/deps program.mojo -o builds/program
```

## Documentation

Cross-cutting: [estimator interfaces and Python differences](docs/interfaces.md),
[shared surface (base, utils, datasets, categorical columns)](docs/shared-surface.md),
[numerical policy](docs/numerics.md), [linear algebra](docs/linalg.md),
[optimization](docs/optimize.md), [model persistence](docs/serialization.md).

Families (one page each: public API status, usage, differences, known gaps, notebooks):

[calibration](docs/calibration.md) ·
[cluster](docs/cluster.md) ·
[compose](docs/compose.md) ·
[covariance](docs/covariance.md) ·
[cross_decomposition](docs/cross_decomposition.md) ·
[decomposition](docs/decomposition.md) ·
[discriminant_analysis](docs/discriminant_analysis.md) ·
[dummy](docs/dummy.md) ·
[ensemble](docs/ensemble.md) ·
[feature_extraction](docs/feature_extraction.md) ·
[feature_selection](docs/feature_selection.md) ·
[frozen](docs/frozen.md) ·
[gaussian_process](docs/gaussian_process.md) ·
[impute](docs/impute.md) ·
[isotonic](docs/isotonic.md) ·
[kernel_approximation](docs/kernel_approximation.md) ·
[kernel_ridge](docs/kernel_ridge.md) ·
[linear_model](docs/linear_model.md) ·
[manifold](docs/manifold.md) ·
[metrics](docs/metrics.md) ·
[mixture](docs/mixture.md) ·
[model_selection](docs/model_selection.md) ·
[multiclass](docs/multiclass.md) ·
[multioutput](docs/multioutput.md) ·
[naive_bayes](docs/naive_bayes.md) ·
[neighbors](docs/neighbors.md) ·
[neural_network](docs/neural_network.md) ·
[pipeline](docs/pipeline.md) ·
[preprocessing](docs/preprocessing.md) ·
[random_projection](docs/random_projection.md) ·
[semi_supervised](docs/semi_supervised.md) ·
[svm](docs/svm.md) ·
[tree](docs/tree.md)

Sparse input, Python bindings and full scikit-learn compatibility are out of
scope for now. Each family page lists its gaps.
