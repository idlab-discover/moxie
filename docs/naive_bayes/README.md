# Naive Bayes

Moxie owns `GaussianNB`, `MultinomialNB`, `ComplementNB`, `BernoulliNB`, and
`CategoricalNB` under `moxie.naive_bayes`, along with their parameter records,
`NaiveBayesClassifier`, `NumericDomain`, `StringDomain`, and `IntListDomain`.
The retired sibling checkout is not a build dependency.

Implementations live in `src/moxie/_nb_*.mojo`. Shared family validation,
label adapters and prediction helpers live in `_naive_bayes_common.mojo` and
`_naive_bayes_dense.mojo`. They use Moxie's current framework, labels, numerical
infrastructure and live dependency assembler. List inputs remain supported by
the canonical estimators. The duplicate legacy estimators were removed after
moving `CategoricalNBParams` and redirecting their remaining tests and consumers.

See [the API](family.md), [coverage](api-surface.md),
[Gaussian arithmetic](gaussian/api.md), and [internal contracts](plumbing.md).
Dense boolean, integer and floating inputs, numeric/string labels, weights,
incremental fitting, probabilities, cloning and fitted copying remain supported.
See [GaussianNB persistence](gaussian/api.md#persistence) and
[count model files](counts/scope.md#native-model-files) for native archives.
See [scope](scope.md) for pending capabilities.
The API documents intentional validation and dtype differences.
Bernoulli per-feature alpha deliberately corrects the pinned reference's
broadcasting bug and uses independent scalar sklearn fits as its oracle.

The [calibration comparison notebook](../../notebooks/calibration/plot_compare_calibration.ipynb)
reproduces the GaussianNB reliability curve and probability histogram from the
scikit-learn gallery. It runs `CalibrationDisplay.from_estimator` on a fitted
native GaussianNB wrapped with `adapt_classifier`, and checks class order,
predictions, probabilities, reliability bins, and histogram counts on the
gallery's 99,900 test rows. Run only this notebook with
`pixi run -e notebooks notebooks notebooks/calibration/plot_compare_calibration.ipynb`.

From the Moxie root:

```sh
pixi run build
pixi run test
pixi run parity
```

Focused checks use `pixi run python tools/naive_bayes_checks.py test` and
`pixi run python tools/naive_bayes_checks.py parity`. Root commands run the same
checks. The source receipt verifies Moxie ownership; an isolated consumer builds
against the root manifest and exercises public imports and fluent operations.
The original missing-input and capability compilation failures, namespace
collision rejection, native numerical and lifecycle contracts, typed labels,
and child regression tests remain covered.

Reference comparisons require scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` in the local `../scikit-learn` checkout.
The family and Gaussian runners verify the installed `naive_bayes.py` bytes.
Prepare the validation environment once:

```sh
uv venv builds/naive-bayes-reference-env
uv pip install --python builds/naive-bayes-reference-env/bin/python ../scikit-learn -Ccompile-args=-j2
pixi run python tools/naive_bayes_checks.py parity
```

Alternatively set `SKLEARN_PYTHON` to that environment's Python. Python is
validation tooling only. The three retained comparisons are
`tests/naive_bayes/check_sklearn.py`, `gaussian/parity.py`, and `counts/parity.py`.
The main suite compiles batches of 32 cases and Gaussian uses batches of 16
to bound compiler memory;
`--start`, `--stop` and `--batch-size` retain reproducible case selection.
Their original tolerances remain unchanged: the main and count suites use
`1e-7 + 1e-7 * abs(expected)`, and Gaussian uses `1e-7` for Float64 and `3e-5`
for explicit Float32 arithmetic. Exact shape, label, count and lifecycle checks
supplement approximate floating comparisons.

To run the focused weighted sigmoid and isotonic calibration comparison
using the same reference, assemble and compile only its fixture:

```sh
python shared/assembly/tools/assemble_family.py --consumer . --lock DEPENDENCIES.json --output builds/deps
mojo build -O3 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/naive_bayes/calibration/parity_runner.mojo -o builds/nb-calibration-parity
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/calibration/parity.py builds/nb-calibration-parity
```

The fixture covers all five classifiers with `cv=2` for Float64 and Float32
features. It also checks all five frozen classifiers with Float64 features and
the four frozen discrete classifiers with Float32 features, using separate
base training data. A second set of fitted and frozen comparisons exercises
Int64, Float32, and Float64 label arrays across the five classifiers. The fixture
checks Float32 label precision, preservation of fitted state after a rejected
label, and range validation when reading classes from a frozen Int64 classifier.
Class order and predictions are exact. Absolute probability
tolerances are `1e-7` for sigmoid to account for optimizer rounding and `1e-12`
for isotonic interpolation. Float32 GaussianNB uses `3e-5` for both methods
because its moments and base probabilities are computed in Float32.

To compare restored numeric-label calibrators with scikit-learn, compile
the archive fixture against the same assembly:

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/naive_bayes/calibration/archive_parity_runner.mojo -o builds/nb-calibration-archives
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/calibration/parity.py builds/nb-calibration-archives --archives
```

The archive fixture round-trips fitted and unfitted calibrators with each
Float32-feature base estimator and with its frozen counterpart. It compares
restored class order, predictions and probabilities for weighted sigmoid and
isotonic calibration. See [the typed archive schemas](../calibration/family.md#native-model-files).

The Boolean-label fixture checks weighted sigmoid and isotonic calibration,
exact class order and predictions, and fitted and unfitted archive round
trips for all five classifiers. It also covers a frozen GaussianNB.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/naive_bayes/calibration/boolean_parity_runner.mojo -o builds/nb-boolean-calibration
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/calibration/boolean_parity.py builds/nb-boolean-calibration
```

To check native string-label archives against scikit-learn, compile the scoped
runner against the assembled current sources and run the oracle with the
pinned validation environment.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/naive_bayes/calibration/string_parity_runner.mojo -o builds/nb-string-archives
builds/naive-bayes-reference-env/bin/python \
  tests/naive_bayes/calibration/string_parity.py builds/nb-string-archives
```

The fixture checks fitted and unfitted archives for all five classifiers with
ordinary and frozen bases. It covers sigmoid, isotonic and temperature
calibration with weighted binary and multiclass targets. The oracle compares
the restored class order, predictions, probabilities and weighted accuracy.
See the [string-label schema names](../calibration/family.md#native-model-files).

To compare calibration of a whole dense Naive Bayes Pipeline after assembling
dependencies, build the focused fixture and run it in the pinned reference
environment.

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps -I tests/compose/support \
  tests/naive_bayes/calibration/test_calibrated_nb_pipeline.mojo -o builds/nb-pipeline-calibration
builds/naive-bayes-reference-env/bin/python \
  tests/naive_bayes/calibration/calibrated_nb_pipeline_parity.py builds/nb-pipeline-calibration
```

To compare Pipeline score routing for native numeric and string calibrators:

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/calibration/test_typed_score_routing.mojo -o builds/nb-typed-score-routing
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/calibration/typed_score_parity.py builds/nb-typed-score-routing
```

This runs GaussianNB behind StandardScaler. It checks that the score alias
survives clone, refit, and fitted and unfitted archives for both label types.

To compare independent base-fit and calibration weights for native labels:

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/calibration/test_typed_fit_routing.mojo -o builds/nb-typed-fit-routing
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/calibration/typed_fit_parity.py builds/nb-typed-fit-routing
```

The oracle checks class order, predictions, and positive-class probabilities
within `4e-8` absolute error for sigmoid calibration. The contract uses
adjacent Int64 labels above `2**53` and UTF-8 strings, Float64 and Float32
features, and a reversed strided calibration-weight vector. It also checks
that rejected metadata preserves the fitted model.

The pre-migration family baseline failed at compilation against current Moxie
traits, so no passing native or parity baseline is claimed. The implementations
now return a mutable reference from `fit`, `partial_fit` and `set_params` and
use the current associated sample-weight type in scoring signatures. Shared
traits and numerical tolerances were not relaxed.

Moxie's compatible Mojo 1.0.0 / MAX 26.5.0 lock remains unchanged. Original
family/child locks and Git history remain in the retired checkout. Attribution
is preserved in [the sklearn notice](../../LICENSES/naive-bayes-scikit-learn.txt).

The preserved count-model benchmark uses pyperf after the focused build:
`pixi run python tools/naive_bayes_benchmark.py`. Keep results in ignored
`benchmarks/`; this integration makes no performance claim.

To compare fit routing through Pipeline with separate or shared requests:

```sh
mojo build -O1 --fp-mode=contract=off -I builds/deps \
  tests/naive_bayes/calibration/test_pipeline_fit_routing.mojo -o builds/nb-pipeline-fit-routing
"${SKLEARN_PYTHON:-builds/naive-bayes-reference-env/bin/python}" \
  tests/naive_bayes/calibration/pipeline_fit_parity.py builds/nb-pipeline-fit-routing
```

The comparison checks exact class order and predictions, with a `4e-8`
absolute probability tolerance for sigmoid optimizer rounding. The native
fixture also checks metadata rejection before fitting and calibration request
persistence through fitted and unfitted archives.
