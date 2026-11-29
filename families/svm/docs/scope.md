# Dense SVM implementation scope

The public dense family implements `SVC`, `NuSVC`, `SVR`, `NuSVR`,
`OneClassSVM`, `LinearSVC`, `LinearSVR`, and `l1_min_c` in pure Mojo.
The assembled `moxie.svm` package imports actual implementations. No public
estimator is a raising declaration or test double.

Kernel estimators support linear, polynomial, RBF, sigmoid, precomputed, and
native callable kernels; numeric, auto, and scale gamma; sample and class
weights where applicable; shrinking and cache limits; capped fitting; OVO/OVR
presentation and tie handling; and seeded classifier probability calibration.
The LIBSVM owner implements standard and nu SMO, support packing, prediction,
and probability coupling. See [kernel API](../algorithms/c_svm/docs/api.md)
and [engine scope](../shared/libsvm/docs/scope.md).

The linear estimators retain their implemented solver modes, intercept behavior,
class/weight handling, and `l1_min_c` bounds. Their restrictions are in the
[linear scope](../algorithms/linear/docs/scope.md).

## Native adaptations and exclusions

- Inputs are dense Float64 or Float32 matrices. Sparse storage, dispatch,
  sparse coefficient conversions, and the sparse `l1_min_c` branch are deferred.
- Kernel `coef_()` is a method, with an error for nonlinear kernels. Native
  callable kernels use an explicit `KernelProvider` for fit and inference.
- Typed parameter records replace dynamic Python dictionaries. Native errors
  use descriptive prefixes. All seven estimators record convergence diagnostics
  in `fit_warnings`. SVC and NuSVC also record the fit-time probability
  deprecation from the pinned reference.
- Classifiers reject weights that remove every positive-weight sample from a
  class. This avoids upstream's inconsistent original-label/compacted-model
  behavior when only some classes disappear. Individual nonpositive-weight
  samples are masked normally.
- Learned arrays own separate storage. Mutating public arrays does not mutate
  the prediction model. Integer random seeds reset per fit; None uses a native
  estimator-owned stream, rather than Python's process-global stream.
- [Kernel](../algorithms/c_svm/docs/api.md#sample-weight-requests) and
  [linear](../algorithms/linear/docs/api.md#sample-weight-requests) estimators expose
  sample-weight requests for fit and for score where supported.
  Multioutput classifiers and regressors forward fit weights to supervised
  SVMs from a typed metadata map. OneClassSVM exposes its fit request through
  the shared fit-only provider. Support for forwarding depends on the parent.
- [Kernel](../algorithms/c_svm/docs/api.md#feature-names) and
  [linear](../algorithms/linear/docs/api.md#feature-names) estimators accept
  explicit feature names for dense arrays and learn names from native
  `ColumnTable` inputs, including tables with mixed numeric storage.
  Python bindings, reflection, pandas output, and Python callable objects
  remain separate work.
- All seven estimators support experimental native model files.
  See the [linear schemas](../algorithms/linear/docs/api.md#native-model-files)
  and [kernel schemas](../algorithms/c_svm/docs/api.md#native-model-files).

These are explicit limits, not claims of full Python sklearn compatibility.

## Verification and migration

`pixi run build` assembles live Moxie sources and compiles the public package.
`pixi run test` runs contracts, real kernel lifecycle tests, and two isolated
consumers. `pixi run parity` builds and compares both engines and public estimator
groups against the pinned local sklearn source. Numerical tolerances and fixture
coverage are recorded with each reproducible suite; they are not universal
accuracy or performance guarantees.

See [migration inputs](migration.md) for module ownership and required checks.
Moxie owns implementation and validation under `families/svm`; the retired
standalone checkout is not a source dependency.
