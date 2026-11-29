# Dense multioutput estimators

The family implements `MultiOutputClassifier`, `MultiOutputRegressor`,
`ClassifierChain`, and `RegressorChain` in pure Mojo. Components are supplied
by the caller and must implement the shared estimator and prediction traits.
The wrappers do not contain a base learning algorithm.

Supported behavior includes independent configuration cloning, replacement on
fit, prediction assembly, typed nested parameter records, subset accuracy and
uniform-average R2. Independent wrappers conditionally support incremental
fitting. Weighted fit delegates to components with `WeightedSupervisedEstimator`.
Independent classifier probabilities are a list of matrices, one per output.

Chains support natural, explicit and integer-seeded random orders, teacher
forcing during ordinary fit, and predicted feature augmentation at inference.
Classifier chains support `predict`, `predict_proba`, `predict_log_proba`, and
`decision_function` feature responses when the component exposes the matching
trait. A preference list selects the first supported response. Probability
and decision outputs are restored to original target order.
`predict_log_proba` computes the logarithm of the final positive probabilities.
Chain CV configuration accepts an integer fold count, a native `KFold` or
`StratifiedKFold`, fixed `ChainFolds`, a typed `ChainSplitter`, or `None`.
A per-fit override can also use a custom `ChainResponses` provider.
Native CV clones components per fold and writes held-out responses in
original sample order. Numeric target columns may use Boolean, Int32, Int64,
Float32, or Float64. Stratification and response class encoding widen Int32
columns losslessly to Int64 for the shared helpers. The component still
receives Int32 targets and the wrapper returns Int32 predictions.

## Current limits

- Inputs are nonempty dense numeric matrices. Feature dtype is a compile-time
  Float32 or Float64 parameter. Numeric targets use NDArray matrices and
  numeric classification labels retain their dtype. Independent classifiers
  and classifier chains also support homogeneous UTF-8 targets through
  `StringTarget`. Classifier chains use sorted Int64 class codes internally.
  Python object targets remain open.
- Independent fits use native CPU threads. The [API](api-surface.md)
  describes worker counts, ordering and failure behavior. Sparse inputs
  remain deferred.
- Random chain order uses `random_order=True`, with an optional integer
  seed, the shared default stream, or a mutable stream borrowed at fit time.
- The default `cv=None` uses true preceding targets. Invalid folds raise Mojo
  errors. Successful fits record native stratification and class-response
  warnings in `fit_warnings`.
- Ordinary fit and both independent wrappers' updates support routing a component's
  sample-weight request from a typed metadata map. Both independent wrappers
  accept direct incremental sample weights with a compatible component.
  Typed parents can discover these weight requests and forward the resolved
  values. All four wrappers also forward multiple aliases to a nested fit
  router using the component's declared fit metadata weight type. Classifier
  updates can route per-output class declarations through a separate typed map
  when the component exposes a classes request.
  Independent fits and full-data chain fits also accept a component-defined
  `fit_params` record for direct forwarding or `fit_metadata` for
  component-defined request resolution. Independent updates also accept
  `partial_fit_params` for direct forwarding or `partial_fit_metadata` for
  component-defined request resolution. Generic parents can discover typed
  fit and incremental capabilities through the multioutput traits.
  Python reflection remains open.
- Numeric `ColumnTable` input preserves fitted feature names at the wrapper.
  Components receive positional matrices in schema order, including when the
  table mixes numeric or Boolean column dtypes. See the [API](api-surface.md)
  for conversion, name checks and incremental fits.
- Experimental model files support `MultiOutputRegressor`,
  `MultiOutputClassifier`, `RegressorChain`, and `ClassifierChain` with an
  explicit component schema. Custom chain splitters also require a splitter
  schema. For UTF-8 labels, select `string_labels=True` on
  `MultiOutputClassifierSchema` or `ClassifierChainSchema`. See
  [model files](README.md#model-files).
- Component inputs must match the wrapper's feature array type. Regressor
  component targets and predictions use the declared NDArray type. Classifier
  components also accept a list of scalars of the declared label dtype, or
  `List[Int]` for Int64 wrapper labels. Incremental classifier components
  use the same type for their targets and class declarations. A component
  using Dummy's tagged `List[Label]` accepts Int64, Float32 or Float64 labels.
  Component probabilities and log probabilities can be Float32 or Float64 NDArrays,
  or a one-element list containing a Float64 NDArray.
  Component decisions use Float32 or Float64 NDArrays. Dtype conversion
  preserves logical order for strided probability and decision results.
  Cross-dtype conversion materializes a contiguous copy when the view has
  gaps or reversed axes. Wrapper probabilities,
  log probabilities and decisions are Float64:
  sklearn's chains return Float64 matrices, and `MultiOutputClassifier` keeps
  each component's values exactly (a Float32 component's probabilities are
  widened, where sklearn would return Float32 arrays). Chains use the
  declared augmentation dtype throughout training, CV and inference.
  Set `feature_dtype=DType.float64` on a chain with Float32 inputs
  to reproduce Float64 augmentation with a compatible component. With dense
  inputs, sklearn's CV and inference buffers promote Float32 features to
  Float64. Its ordinary fit instead follows NumPy promotion of the feature
  and target dtypes. Mojo components use one static feature dtype.
  Wrapper sample weights are Float64 and are narrowed for Float32-weight
  components. Narrowing preserves logical sample order for strided weight
  vectors in fit and partial fit. Noncontiguous vectors are materialized
  before conversion, and values must be finite in the component dtype.
  Classifier wrappers also accept components with List[Float64]
  weights, validating the wrapper weights as a vector before conversion.
  Independent classifiers honor the fitted probability-column order of
  components implementing `ClassifierClasses`. Other components must use sorted
  observed labels or the complete class vectors passed to first `partial_fit`.
  Chains use the fitted class order of components implementing
  `ClassifierClasses`, in learned link order. Components without that trait
  use sorted observed labels. Binary inference selects the last fitted class's
  probability. Native CV uses the component's second column for complete folds
  and aligns incomplete folds by global class code before selecting a column.
  UTF-8 predictions decode the chain's sorted internal codes independently of
  the exposed probability-column order.

These limits mean this is not full scikit-learn parity. See
[API usage](api-surface.md) for native calls and [plumbing](plumbing.md) for the
reused layout helpers.

## Validation

The [multioutput test guide](README.md) lists scoped contract and parity
commands. The contract checks include isolated consumers, live-source
provenance and missing required capabilities. The parity runner compares
predictions with the recorded local sklearn module,
including chains with two-fold out-of-fold responses. It also compares
independent and chain probabilities, chain log probabilities and probability
feature responses, seeded chain order, subset accuracy, weighted accuracy,
uniform-average R2 and weighted fitting. Discrete predictions and orders
must match exactly. Floating-point comparisons use the component-specific
tolerances recorded in the [multioutput test guide](README.md). Test-only
components include a one-nearest-neighbor implementation and a weighted mean.
These comparisons establish wrapper behavior for the tested cases, not parity
with every possible base estimator. No performance claim is made.
