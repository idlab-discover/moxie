# BernoulliRBM

Import `BernoulliRBM` from `moxie.neural_network`.

The default storage type is Float64; select `BernoulliRBM[DType.float32]` for
Float32 fit/transform. Inputs are finite, nonempty rank-2 NuMojo NDArrays.
Arbitrary strides are accepted, and fit materializes each minibatch.
Weights currently use C layout, with normal draws generated in logical C order.
The reference materializes F layout; this physical layout difference does not
change matrix shapes or the initialization sequence.

Constructor parameters retain the reference names and defaults: n_components=256,
learning_rate=0.1, batch_size=10, n_iter=10, verbose=0, random_state=None.
Fit, `partial_fit` and `set_params` return a mutable borrow of the same model.
For example, `model.partial_fit(X).transform(X)` transforms with the updated
model. Use `_ = model.partial_fit(X)` to discard the borrow. Pass the typed
`RBMParams` record from `get_params()` to
replace all settings, or use keyword arguments such as
`model.set_params(learning_rate=0.06)` to update only the supplied settings.
For `random_state`, pass `Optional[Int](42)` to set a seed or
`Optional[Optional[Int]](Optional[Int]())` to clear it. Omitting the argument
preserves the setting. Updates preserve learned state and fit validates the
new settings. `clone(model)` from moxie.base returns
unfitted configuration. Learned attributes are components_, intercept_hidden_,
intercept_visible_, h_samples_ and n_features_in_. Empty arrays before fitting
are a native representation, not fitted results.

Implemented methods: fit, transform, fit_transform, gibbs, score_samples,
get_feature_names_out, get_n_features_in, get_params, set_params and partial_fit.
Transform returns `(samples, components)`, Gibbs returns a bool array
`(samples, features)`, and score_samples returns a vector `(samples,)`.
Feature names are a native List[String] beginning with `bernoullirbm0`.
Optional input feature names are validated for length; named-data containers
and Python's conditional feature_names_in_ are binding work.

To start with `partial_fit`, use `BernoulliRBM[DType.float64]` (the default).
It accepts Float32 and Float64 batches and initializes Float64 learned arrays,
as scikit-learn does. Float32 batches are converted to Float64 by value, in logical
row order. After a Float32 `fit`, call `partial_fit` on the same
`BernoulliRBM[DType.float32]` model with Float32 batches. The positive phase and
parameter updates use Float64 arithmetic. Stored parameters and fantasy particles
retain Float32. The model dtype is fixed at compile time, so a Float32 model
requires an initial `fit` before `partial_fit`. Other methods take inputs of the
model dtype.

Integer random_state resets at ordinary fit and score calls; Gibbs and
partial_fit retain an owned advancing stream. For random_state=None, retain
one application-owned RandomState (or entropy_state()) and pass it as the
second argument to fit, fit_transform, partial_fit, gibbs and score_samples.
The context is borrowed mutably and advances in place. Calls without that
required context raise an error instead of silently inventing a new stream.
Use the same context consistently across methods for mutable-stream semantics.

There is no supervised score, predict, predict_proba or sample-weight fit.
The typed input interface excludes sparse input without densification.
Errors use Mojo Error strings with ValueError/NotFittedError prefixes.
Verbose output matches the reference line
`[BernoulliRBM] Iteration k, pseudo-likelihood = %.2f, time = %.2fs`; the mean
is accumulated in Float64 and the time is wall-clock.

BernoulliRBM declares the shared `FeatureNamesOut` and `InputFeatureCount`
traits: `get_n_features_in()` mirrors sklearn's `n_features_in_` (raises before
fit), so `Pipeline.n_features_in_()` and `make_union(BernoulliRBM(), ...)`
feature names (`bernoullirbm__bernoullirbm0`) work.
Native `model.copy()` retains the fitted arrays and owned random stream in an
independent snapshot. This supports copyable pipelines inside
`ColumnTransformer` and fitted access through `named_transformers_[T]`.
Use an integer seed when fitting RBM through those composition entry points.

Run `pixi run start` for a Float64 example. See [scope](scope.md) for validation
status and deferred sparse branches. Private initialize/update/mean_hiddens,
free_energy and underscored helpers are implementation details, not additional
public estimators.

From the Moxie root, run `python families/neural_network/tools/integration.py rbm`
with the locked toolchain. The command compiles the RBM contracts, examples and
Pipeline and FeatureUnion tests, then compares RBM kernels, fit and incremental
lifecycle sequences against pinned scikit-learn.


## Native persistence

Use the experimental native archive with the schema for the model's dtype.
The schema defaults to Float64, as does the estimator.

```mojo
from moxie.neural_network.rbm_serialization import BernoulliRBMSchema
from moxie.serialization import save_model, load_model

save_model[BernoulliRBMSchema[DType.float32]](model, "rbm.moxie")
var restored = load_model[BernoulliRBMSchema[DType.float32]]("rbm.moxie")
```

A round trip preserves valid constructor settings, including updates made
after fitting, separately from the learned arrays and feature count. Loaded
arrays are independent and use C layout. The saved RNG state includes the
advancing stream owned by Gibbs and incremental fitting, including any cached
Gaussian draw. When you pass an application-owned `RandomState`, keep that
context and pass it again to continue its stream after loading. The file
contains only estimator-owned state. Load restores fitted results without
calling fit and preserves the unfitted behavior of an unfitted model.

See the [archive contract](../../../../../docs/serialization.md) for format
and load limits.
