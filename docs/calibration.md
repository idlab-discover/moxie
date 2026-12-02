# Probability calibration (`moxie.calibration`, mirrors `sklearn.calibration`)

`moxie.calibration` implements `CalibratedClassifierCV` (sigmoid, isotonic and
temperature calibration, ensemble and pooled modes), `calibration_curve` and
`CalibrationDisplay` with native SVG rendering, all in pure Mojo. Features are
dense NuMojo `NDArray[DType.float32]` or `NDArray[DType.float64]` matrices or
a numeric `moxie.compose.ColumnTable`; Float32 features are widened to Float64
at the calibration boundary. The core estimator uses Float64 integral labels;
typed wrappers preserve native numeric or string labels. Base classifiers are
plugged in through adapters. An optional Matplotlib renderer uses Python
interop.

## Public API

| Name | Status | Key notes |
| --- | --- | --- |
| `CalibratedClassifierCV` | partial | `estimator=None` (→ adapted `LinearSVC(random_state=0)`), `method="sigmoid"`, `cv=None`, `n_jobs=None`, `ensemble="auto"`. `fit`, `predict`, `predict_proba`, `score`, `classes_`, `n_features_in_`, `feature_names_in_`, `calibrated_classifiers_`, typed fit/score requests, `get_params`/`set_params`. |
| `calibration_curve` | partial | `pos_label=None`, `n_bins=5` or `"cube_root"`, `strategy="uniform"`/`"quantile"`. Float32/Float64 numeric labels or `List[String]` labels. |
| `CalibrationDisplay` | partial | Constructor, `from_predictions`, `from_estimator`, `plot`; `line_`, `ax_`, `figure_` are native records; SVG via `figure_.savefig`. |

Native extension exports:

- Label-preserving wrappers: `CalibratedNumericClassifierCV`,
  `make_numeric_calibrator`, `CalibratedStringClassifierCV`.
- Adapters: `adapt_classifier`, `ClassifierCalibrationAdapter`,
  `FrozenCalibrationEstimator`.
- Traits/records: `CalibratedClassifier`, `CalibrationEstimator`,
  `CalibrationFitParams`, `CalibratedClassifierParams`, `CalibrationCV`,
  `CalibrationSplit`.
- Display: `CalibrationDisplayEstimator`, `CalibrationAxes`,
  `CalibrationFigure`, `CalibrationLine`; `moxie.calibration_matplotlib.plot_matplotlib`
  and `MatplotlibCalibrationPlot`.
- Model selection: `CalibratedCVAdapter`, `CalibratedNumericCVAdapter`,
  `CalibratedStringCVAdapter`, `CalibrationSearchValue`,
  `GroupedCalibratedCVAdapter`, `GroupedCalibratedNumericCVAdapter`,
  `GroupedCalibratedStringCVAdapter`, `GroupedCalibrationMetadata`.
- Persistence: `moxie.calibration_serialization` schemas (see below).

## Usage

```mojo
from moxie.calibration import CalibratedClassifierCV, adapt_classifier
from moxie.naive_bayes import GaussianNB

var model = CalibratedClassifierCV(
    adapt_classifier(GaussianNB()), method="sigmoid", cv=5
)
model.fit(X, y)
var probabilities = model.predict_proba(X_test)
var labels = model.predict(X_test)
```

```mojo
from moxie.calibration import CalibratedStringClassifierCV, CalibrationDisplay, CalibrationAxes
from moxie.naive_bayes import GaussianNB, StringDomain

var calibrated = CalibratedStringClassifierCV(
    GaussianNB[StringDomain](), method="sigmoid", cv=2,
)
_ = calibrated.fit(X, string_labels)

var axes = CalibrationAxes()
var display = CalibrationDisplay.from_estimator(model, X_test, y_test, ax=axes)
display.figure_.value().savefig("reliability.svg")
```

## Differences from scikit-learn

- Base classifiers enter through `adapt_classifier(...)` rather than duck
  typing. It supports the five Naive Bayes classifiers, LDA/QDA,
  LogisticRegression, LinearSVC, SVC, NuSVC, and any dense classifier exposing
  ordered numeric classes (`ClassifierClasses`) with a decision or probability
  response (e.g. RidgeClassifier, GaussianProcessClassifier, single-label
  MLPClassifier), plus Pipelines ending in such classifiers and
  `FrozenEstimator` handles. Decision scores are preferred; probabilities are
  used when no decision function exists. Custom classifiers use
  `ClassifierCalibrationAdapter(estimator, read_classes, name)` or implement
  `CalibrationEstimator` directly.
- `CalibratedClassifierCV` targets, classes and predictions are Float64 with
  integral labels in ±(2⁵³ − 1). Use `make_numeric_calibrator` /
  `CalibratedNumericClassifierCV` to keep Bool, 8–64-bit integer (including
  UInt64 beyond 2⁵³), Float32 or Float64 labels, and
  `CalibratedStringClassifierCV` for `StringTarget` / `List[String]` labels.
- `cv` accepts `None` (5 stratified folds), an integer, `KFold`,
  `StratifiedKFold`, `GroupKFold`, `StratifiedGroupKFold`, or a materialized
  `List[CalibrationSplit]`. Shuffled splitters need an integer seed. Other
  splitter objects must be materialized. Groups are passed as
  `fit(..., groups=SplitLabels(...))` or Pipeline `groups_metadata=`.
- `n_jobs` uses native MAX CPU workers capped at the fold count; `0` raises.
- `**fit_params` is a typed `CalibrationFitParams` record that chooses which
  fields are row-sliced. Weight routing uses `fit(..., metadata={...})` with
  Float64 arrays plus the base classifier's `set_fit_request`; the calibrator's
  own `set_fit_request` / `set_score_request` serve parent Pipelines.
- Sigmoid uses Newton with backtracking (not L-BFGS) and temperature uses
  golden-section search over log-beta in [-10, 10] (not Brent); coefficients
  are close but not bitwise equal. Temperature always encodes labels as
  consecutive codes, correcting the pinned reference's handling of
  nonconsecutive numeric labels.
- `feature_names_in_` comes from the calibration input (also for frozen bases);
  sklearn reads it from the fitted base. Unnamed arrays are accepted
  positionally without a warning.
- `get_params()` returns `CalibratedClassifierParams` holding the typed base;
  nested params go through `params.estimator.get_params()`, not
  `estimator__name` keys. `fit`/`set_params` return a mutable borrow.
- `calibrated_classifiers_` holds native pairs with typed sigmoid (`a_`, `b_`),
  isotonic and temperature (`beta_`) models.
- `CalibrationDisplay.plot` mutates in place, returns nothing and stores owned
  snapshots; style keywords are `color`, `alpha`, `marker` (`"s"`, `"o"`, `""`)
  and `linestyle`. Pass the same `CalibrationAxes` to overlay curves.
  `plot_matplotlib(display, plot_kwargs=Python.dict(...))` returns live
  Matplotlib handles.
- Native tags via `moxie.base.get_tags` cover the two-dimensional input flag
  only; no sparse or Array API flags.
- No warning is emitted for the `cv=None` minority-class case sklearn warns on.

## Known gaps and numerical limits

- No sparse input.
- `CalibrationDisplay.from_predictions` / `from_estimator` take Float64 labels
  only; use `calibration_curve` for string-label binning.
  `from_estimator` requires `CalibrationDisplayEstimator` and a binary
  probability response.
- Temperature ensemble folds missing a training class raise.
- SVC/NuSVC multiclass calibration requires the default one-vs-rest decision
  shape and a built-in kernel; the three-class one-vs-one case sklearn accepts
  raises. LDA/QDA bases must be fitted unweighted.
- Persistence covers default/explicit LinearSVC, SVC, NuSVC, the five Naive
  Bayes models and LDA/QDA (ordinary and frozen; Float64, Float32, List,
  numeric and string label variants) through the `Calibrated*Schema` types in
  `moxie.calibration_serialization` and the shared [serialization](serialization.md)
  API. LogisticRegression, Pipeline and custom-reader bases have no schema.
- Curve/isotonic results agree with sklearn within `2e-12 * (1 + |expected|)`;
  sigmoid/temperature probabilities within `5e-6 * (1 + |expected|)` because
  the optimizers differ. See [numerics](numerics.md).

## Internal structure

`src/moxie/calibration.mojo` is the facade. Core estimator and wrappers:
`_calibration_cv.mojo`; sigmoid/isotonic/temperature: `_calibration_algorithms.mojo`;
adapters: `_calibration_adapter.mojo`, `_calibration_estimator.mojo`,
`_calibration_frozen.mojo`; splits: `_calibration_splits.mojo`; curves and
displays: `_calibration_curve.mojo`, `_calibration_display.mojo`,
`calibration_matplotlib.mojo`; model-selection adapters:
`_calibration_model_selection.mojo`. Isotonic fitting delegates to
`moxie.isotonic.IsotonicRegression`.

See also [naive_bayes](naive_bayes.md), [interfaces](interfaces.md).

## Notebooks

- [plot_calibration.ipynb](../notebooks/calibration/plot_calibration.ipynb)
- [plot_compare_calibration.ipynb](../notebooks/calibration/plot_compare_calibration.ipynb)
- Naive Bayes calibration curve: [plot_calibration_curve.ipynb](../notebooks/naive_bayes/plot_calibration_curve.ipynb)
