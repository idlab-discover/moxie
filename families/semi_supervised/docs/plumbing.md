# Dense semi-supervised extension contracts

The family owns `moxie.semi_supervised._contracts`, `_affinity`, `_probability`,
`_label_propagation`, `_self_training`, `_gaussian_adapter`,
`_logistic_adapter`, `_numeric_adapter`, `_calibrated_adapter`, and `_svc_adapter`.
Both graph estimators consume the same affinity and normalization engines. The foundation
capability traits remain unchanged. [Family development](development.md) defines
the repository ownership boundary; [the API guide](api-surface.md) describes the
concrete estimator interfaces.

## Storage and labels

Features use `numojo.NDArray[float32/float64]` with samples in rows. `Shape` and
`Item` remain the numerical owner's metadata types. A fitted graph owns a deep
`.copy()` of input features; `.view()` deliberately shares storage. Strides are
in elements. Strided copies may retain the entire backing allocation. No new
generic array container is introduced. Concurrent caller mutation is unsupported.

`ClassEncoding[T]` owns a nonempty, duplicate-free vocabulary. It preserves the
supplied order. Graph fitting discovers sorted labels; self-training preserves
its estimator's exact class order. `integer_targets` maps integer `-1` to `None`;
other negative integers remain labels. String labels use `Optional[String]`,
with `None` for missing labels. The string `"-1"` is a label. Encoded classes are
`-1` or integers in `[0, n_classes)`. Decoding rejects missing or invalid codes.

`validate_features` checks dense rank, nonempty axes and target length;
`snapshot_features` additionally copies. These helpers do not check finiteness.
Graph fitting checks finite features; self-training delegates that policy to its
estimator. `validate_probability_shape` checks rank and exact row/class axes,
including empty probability batches. Public estimators require nonempty queries.

## Graph operations

`DenseAffinity.Input` is the dense feature type. Its
`affinity(train, query) -> NDArray[float64]` returns an owned matrix of shape
`(n_train, n_query)`. Training calls it with `(X, X)`. Consumers validate output
shape and preserve asymmetric values. Spreading uses column degrees excluding
the diagonal, following SciPy's normalized Laplacian convention. Affinity and
transition normalization are distinct operations.

`ProbabilityNormalizer.normalize(values, zero_mass)` returns owned Float64 data
of the same shape. `ZeroMassPolicy.PRESERVE` replaces exactly zero denominators
with one; `IEEE_DIVIDE` leaves IEEE division unchanged. Unknown policies raise.
There is no epsilon, clipping, calibration, or uniform fallback. Row sums use
`moxie.utils.extmath.sum_axis2d`; ordinary finite diffusion uses accepted rank-two
NuMojo matrix multiplication. RBF uses shared squared norms and matrix products.

## Self-training adapters

`ProbabilisticEstimatorAdapter` declares associated `Input` and categorical
`Label`, and requires:

- `clone_unfitted() raises -> Self`, recursively cloning constructor configuration.
- `fit(mut self, X, y: List[Label]) raises`, replacing learned state.
- `classes() raises -> List[Label]`, returning an owned ordered vocabulary.
- `predict_proba(X) raises -> NDArray[float64]`, returning owned probabilities.
- `probability_threshold(threshold)` returns the cutoff used for comparison.
  It defaults to the configured Float64 cutoff. An adapter that widens native
  Float32 probabilities rounds the cutoff to Float32 before widening it,
  matching the scalar comparison in the pinned reference.
- `has_predict_proba() raises -> Bool`, defaulting to true. Adapters with
  configuration- or fit-dependent probability methods delegate the query to
  their base. Self-training checks it on the fitted adapter before requesting
  probabilities for pseudo-labeling or inference.

The associated `uses_integer_sentinel` value defaults to whether `Label` is
`Int`. Self-training uses it as the default for its `integer_sentinel`
parameter. An `Int` adapter or its caller can select `False` to allow
any base-supported class label in a `List[Optional[Int]]` target. Adapters
with floating-point scalar aliases can declare `False` explicitly so Mojo
1.0 resolves the target type in generic callers such as pipelines.

`ScoringEstimatorAdapter` optionally adds delegated `score(X, y)`.
`DirectScoreWeightEstimatorAdapter` extends it with
`score_with_weights(X, y, weights)` for explicit `sample_weight` arguments.
`ScoreWeightEstimatorAdapter` also supplies an owned `score_weight_request()`
from the base classifier's configuration. Self-training exposes this request
to a parent pipeline and delegates resolved weights to the fitted adapter.
The fit request stays unset.
`PredictingEstimatorAdapter`, `LogProbabilityEstimatorAdapter`, and
`DecisionEstimatorAdapter` optionally add their namesake methods. An adapter
need not expose unsupported methods. `LogProbabilityEstimatorAdapter` defaults
`has_predict_log_proba()` to true. Adapters with conditional log probabilities
override that query. When the generic adapter wraps another self-training
classifier, it uses a family-local contract for log probabilities and their
availability. The contract supports wrappers whose adapters lack `predict`.
For other native classifiers it uses the base's `ProbabilityAvailability`
when present. An optional non-capturing `has_predict_log_proba` check passed
to `ClassifierAdapter` overrides this default for bases with a native
log-probability method. Configuration clones retain the check. A separate
probability reader controls only `predict_proba`.
Self-training checks the fitted adapter before delegating log-probability inference.
Self-training checks its own fitted state,
even if the constructor received a fitted estimator. Probability values are
consumed directly, without renormalization. Subset matrices and target lists
are owned, and the original estimator is never fitted by the wrapper.

`GaussianNBAdapter` imports the Naive Bayes owner's implementation and the
shared label owner from their current Moxie sources. It widens Float32 probability
outputs to Float64 without changing column order. Numax is explicitly authorized
for this integration. `GraphClassifierAdapter` supports integer and string labels
and serves as another real classifier composition target.

`LogisticRegressionAdapter` uses the linear-model owner's native classifier
and its existing optimizer dependency. It converts owned target and prediction
vectors at the adapter boundary and copies fitted class labels in their original
order. The adapter delegates fit, prediction and scoring to the classifier.

`ClassifierAdapter` reads class order through Moxie's shared
`ClassifierClasses` trait or a typed function supplied by the caller.
The function reads the fitted estimator and returns its owned classes in
target storage and probability-column order. It must be a non-capturing
function so clones can retain the reader with the estimator configuration.
The single-reader constructor uses the shared probability trait. The
native probability and log-probability paths accept a matrix or a list
containing one matrix in Float32 or Float64. They use the same widening path
as explicit Float32 probability readers. The
two-reader constructor accepts a base with the shared supervised-fit trait
and a non-capturing reader returning its owned probability matrix. Its
compile-time `probability_dtype` defaults to Float64 and also accepts
Float32. Float32 readers use the same stride-aware widening as shared-trait
probability responses.
For an inner `SelfTrainingClassifier`, the adapter can also obtain ordered
classes, Float64 probabilities, and probability availability directly from
the wrapper through a family-local contract. This supports nested fitting
even when the inner wrapper has no `predict` method.
The explicit probability reader can also take a keyword-only
`has_predict_proba` function. This non-capturing function borrows the base
estimator, may raise, and returns whether the reader is currently available.
Configuration clones retain it with the response reader. The default for an
explicit reader is always available.
Prediction, scoring, and score-weight routing follow the base's
prediction, scoring, and metadata request traits.
The scorer may use a Float64 weight vector with Float32 features, as native
decision trees do. When the base supports score-weight routing, the adapter
widens the supplied Float32 weights in logical order for a Float64 scorer.
The adapter borrows plain list targets directly. It wraps known labels in
`Optional` for tagged targets and unwraps returned classes, rejecting missing
labels. It materializes dense vectors in the base's target dtype and rank-one
`StringTarget` values for classifiers that use the shared string storage.
It infers `Int` or `String` from supported target types and `Bool` from
`NDArray[DType.bool]`. The Boolean array path converts directly between
Boolean scalars and `Bool` lists. `adapt_boolean_classifier` selects `Bool`
and tagged targets explicitly so the locked compiler can resolve nested
Boolean compositions.
For other list element types, specify the label type explicitly.
`NumericClassifierAdapter` selects `Int` explicitly.
`adapt_floating_classifier` derives `Float32` or `Float64` from the base's
`NumericClassifierClasses.ClassLabelDType` and uses its ordered class getter.
The overload with an explicit class reader derives the dtype from the
reader's rank-one array result, which must match the base's target type.
Both forms select tagged self-training targets at compile time.
`adapt_integral_classifier` selects an integral label dtype from the
base's declaration or from an explicit rank-one array class reader and
uses tagged targets. Array conversions copy scalar values at their
declared dtype, preserving class identities and probability-column order.
The ordinary `NumericClassifierAdapter` continues to use `List[Int]` and
the integer sentinel.
The adapter uses NuMojo coordinate indexing for strided labels. For a
strided Float32 response, it calls `contiguous()` before `astype()` because
the dtype cast reads consecutive elements.

`CalibratedClassifierAdapter` uses the calibration owner's classifier and
validates integer label range before converting targets to Float64. It
delegates clone, fit, prediction, probability, and scoring and converts
ordered classes and predictions back to owned integer lists.

`SVCAdapter` delegates to the SVM owner's native dense SVC and uses its typed
target lists directly. It copies the fitted vocabulary and delegates
configuration-only cloning to SVC. The focused closure consumes the C-SVM
owner, the native LIBSVM engine, and their shared trait dependencies.
`CallableSVCAdapter` owns a copyable `KernelProvider` and delegates to the
same owner's callable fit and inference overloads. The provider's copy
semantics must give a configuration clone its own state. SVC owns the
selected training rows used for later kernel evaluation.
Use `adapt_floating_svc` to construct either adapter with an explicit tagged
target contract. The factory infers the label dtype from SVC's scalar type
and supplies the compile-time sentinel value required by the locked compiler
to resolve generic pipeline targets.

## Assembly and verification

The primary family checks use Moxie's full `DEPENDENCIES.json` assembly.
The two isolated consumers use the focused `DEPENDENCIES.lock.json` closure;
the legacy filename does not pin source revisions. All projects follow current
local sources.
`tools/dependencies.py` reads their declared sources from the working tree and
records HEAD revisions and hashes in `builds/effective-lock.json`. No historical
pins or cached snapshots are used.

Family modules and fixture modules are live inputs; edits do not require
repinning their contents. Each consumer gets one `builds/deps` namespace.
Module and export collisions fail before replacing an existing valid assembly.
The focused closure includes calibration's splitters and the logistic solver's
dense SAG engine. Both use the shared RNG module. Published baseline tags remain
unchanged.

Use Mojo 1.0.0 / MAX 26.5.0 with the current local NuMojo source. From Moxie, run
`pixi run semi-supervised-test` and `pixi run semi-supervised-parity`. The latter records oracle revisions,
source hashes, tolerances, flags, and results in ignored `builds/parity`.
