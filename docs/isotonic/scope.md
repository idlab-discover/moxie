# Dense isotonic scope

Supported exports are `IsotonicRegression`, `isotonic_regression`, and
`check_increasing` in `moxie.isotonic`, based on scikit-learn revision
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
The module also exports `IsotonicCVAdapter`, `IsotonicScorer`, and
`IsotonicSearchValue` for [model selection](api.md#composition).
`moxie.isotonic_serialization` provides `IsotonicRegressionSchema[dtype]`
for [native persistence](api.md#persistence).

Dense Float64 and Float32 NDArrays and lists support weighted PAVA, increasing/decreasing
fits, automatic direction, predictor tie consolidation, threshold compression,
linear interpolation, lower/upper bounds and all three out-of-bounds modes.
The estimator accepts 1-D and one-column X and returns 1-D predictions.
Both public helpers accept 1-D NDArrays and Lists. `check_increasing` also
accepts one-column arrays.
Fit, predict, transform, fit_transform, weighted R², clone, parameter updates,
feature names and repeated fitting are covered by native contracts. Failed
refits preserve the previous fitted state, an explicit transactional adaptation.
The default dtype is Float64; use `IsotonicRegression[DType.float32]` for Float32.

Deferred sparse exports/branches: **none**. The reference estimator explicitly
uses `accept_sparse=False` in `sklearn/isotonic.py::IsotonicRegression.fit`.
No sparse container, conversion, solver or automatic densification is exposed.
There are no unsupported sparse defaults or required dense mode selections.
Shared sparse infrastructure remains deferred by the workspace policy.

The List interface and PAVA workspace are retained. The current numerical
policy and compatible Mojo/MAX toolchain apply; this algorithm adds no generic
container or shared numerical operations. Moxie's live assembly supplies
estimator traits, clone and fitted-state validation. Moxie owns
`src/moxie/isotonic.mojo`; no sibling isotonic checkout or historical framework
snapshot is consumed.

Language adaptations include compile-time dtype selection, explicit conversion
of integer/mixed-dtype inputs, same-dtype weight vectors, fluent in-place fit and typed
parameter records. Automatic direction records fit diagnostics through
`fit_warnings`. Direct direction checks and singleton R² use standard error
for reference warnings. Isotonic exposes typed sample-weight requests for fit
and score, with forwarding in supervised Pipeline and typed model-selection
entry points. Python bindings, reflection and pandas/Polars output remain open.
Direct `f_` is a native method. The feature-name method accepts and ignores
input names. See [API](api.md)
for validation differences and copy/ownership semantics.

Validation commands from the Moxie root:

```sh
pixi run python tools/isotonic_checks.py test
pixi run python tools/isotonic_checks.py parity
```

The build compiles the live assembled package. Ownership checks compare
assembled isotonic bytes with the Moxie-owned source. Native
tests cover invalid shapes, empty/nonfinite inputs, weight errors, unfitted
access and failed refits. Compile-failure checks reject implicit mixed-dtype
conversion and integral List targets in the ordered helper. Parity executes
the pinned local Python module and a locally compiled copy of its Cython tie engine.
Float64 and Float32 cases cover both public helpers with NDArrays and Lists,
weighted scores, scaler pipeline predictions, interpolator reconstruction,
validation edges and diagnostics. They also cover sample-weight request
resolution, persistence and input tags.
Threshold counts, X thresholds, domain and direction must match exactly. Value tolerances
are `2e-12` for Float64 and `2e-6` for Float32, allowing pooling/reduction order
and rounding differences. Python and SciPy are validation tools only.

The reproducible performance driver is `tools/isotonic_benchmark.py`; generated timing,
environment and peak-RSS evidence stays in ignored `benchmarks/`. This scope
does not claim full Python API compatibility or performance superiority.
