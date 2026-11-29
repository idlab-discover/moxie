# Dense FastICA

`from moxie.decomposition import FastICA, fastica` separates linearly mixed
non-Gaussian sources (Hyvarinen et al., *Independent Component Analysis*,
Tables 8.3/8.4), following local scikit-learn
`sklearn/decomposition/_fastica.py` at `4358542a1bd39af2e7e1cbace8b9fed067473c5b`.
Float32 and Float64 input are supported; learned arrays keep the input dtype.

```mojo
var ica = FastICA(n_components=2, random_state=0)
var sources = ica.fit_transform(X)            # (n_samples, 2)
var remixed = ica.inverse_transform(sources)  # (n_samples, n_features)
```

See [the example](../examples/fastica.mojo).

## API

Defaults follow sklearn: `n_components=None`, `algorithm="parallel"`
(or `"deflation"`), `whiten="unit-variance"` (`WhitenOption`, a
`Variant[String, Bool]`: `"unit-variance"`, `"arbitrary-variance"` or `False`),
`fun="logcosh"` (`"exp"`, `"cube"`), `fun_args=None`
(`Dict[String, Float64]`; key `"alpha"` must lie in [1, 2] and, as in sklearn,
other keys are ignored), `max_iter=200`, `tol=1e-4`,
`w_init=None` (Float64 `(k, k)`), `whiten_solver="svd"` (or `"eigh"`),
`random_state=None` (an integer or None; NumPy `RandomState` objects are not
accepted). With Float32 input and an explicit `w_init`, sklearn's learned
arrays come out Float64; Moxie keeps the input dtype.
Learned: `components_ (k, p)`, `mixing_ (p, k)`, `mean_`, `whitening_ (k, p)`
(absent when `whiten=False`), `n_iter_`, `n_features_in_`, and
`feature_names_in_: Optional[List[String]]`.
Methods: `fit`, `fit_transform` (sources), `transform`, `inverse_transform`
(the last two accept a `copy` keyword and borrow their input),
`get_feature_names_out` (`fastica0`, ...), typed `get_params`/`set_params`
(`FastICAParams`), `__sklearn_clone__`.

`fit`, `fit_transform` and `transform` accept a numeric
`ColumnTable[dtype]`. A successful table fit stores the schema's column names
in order, and a successful array fit clears them. After a named fit, named
projection requires matching names and order. Explicit names supplied to
`get_feature_names_out` must also match. Switching between tables and arrays
at inference uses positional matching without scikit-learn's warning.
Table projection borrows its input for either value of `copy`.

Use `transform_inplace(X)` for scikit-learn's mutable `transform(X, copy=False)`
behavior. It returns owned sources and, after successful projection, subtracts
the fitted mean from mutable `X` when the fit used whitening. Both float dtypes
and strided views with non-overlapping elements are supported. With
`whiten=False`, it preserves `X`. Projection uses a contiguous work matrix,
with centering fused into the copy when a fitted mean is present.

`FastICA.copy()` owns independent copies of the configuration and learned
arrays. `clone(model)` copies configuration and starts unfitted. The fitted
copy capability also allows `FastICA` inside a typed transforming pipeline.

`fastica(X, ...)` returns a `FastICAResult` record with `K`, `W`, `S`,
`X_mean` and `n_iter` (the reference's positional list); `return_X_mean` and
`return_n_iter` are accepted for signature parity and the record always holds
both. `compute_sources=False` leaves `S` empty except under
`whiten="unit-variance"`, where the reference computes the sources for the
variance scaling and returns them.

After `fit` or `fit_transform`, read `fit_warnings` for ordered
`moxie.warnings.FitWarning` records. The functional `FastICAResult`
also carries `fit_warnings`. The records use scikit-learn's categories and
messages for ignored or clipped `n_components`, small eigenvalues during
`eigh` whitening, and an exhausted parallel iteration budget. Convergence
on the final allowed iteration leaves no convergence warning. Successful
refits replace the list, and clones start with an empty list.
`FastICASchema` writes version 3 for named fits and version 2 for positional
or unfitted models. Both versions preserve warnings. Version 1 archives load
with an empty warning list, and versions 1 and 2 load with no input names.

Behavior matches the reference, including: `n_components` clipped to
`min(n_samples, n_features)` and ignored for `whiten=False`; whitening by
economy SVD (shared engine) or eigen-decomposition of `Xc^T X` (mojo-linalg,
eigenvalues floored at `10 eps`) with the `u *= sign(u[0])` convention;
`w_init` drawn from the seeded NumPy-compatible RandomState; symmetric
decorrelation `(W W^T)^{-1/2} W` via mojo-linalg `symmetric_eigh`;
unit-variance rescaling; `mixing_ = pinv(components_)` via mojo-linalg SVD
with scipy's default cutoff.

Python callables for `fun` require bindings. `whiten=False` requires
`n_samples >= n_features`, where the reference fails with a shape error.

## Validation

The FastICA parity suite runs 204 cases against the pinned source across both algorithms,
all three nonlinearities, both whitening modes and solvers, `alpha=1.5`,
truncated/tight `tol`/`max_iter`, custom `w_init`, `fit` versus
`fit_transform`, the `fastica` function, clipped `n_components` and
`whiten=False`, with tall and wide matrices in Float64 and Float32. Sources,
unmixing, mixing, whitening, and training and held-out round trips are compared
directly (same RNG draws and sign conventions, no permutation matching).
The native driver checks exact matrix shapes for estimator factors, training
sources, projections, and reconstructions. Single-row held-out cases exercise
all three whitening settings, including a one-component projection. The
native contract checks that borrowed inference preserves a strided row and its
projected sources, and that mutable inference centers only the selected view.
The parity driver compares the mutable projection and caller buffer against
scikit-learn's `copy=False`, with an absolute buffer tolerance of eight
input-dtype epsilons scaled by the training data magnitude when whitening is
enabled and exact agreement otherwise. Tolerances: Float64 1e-6, Float32 2e-2 relative and
absolute (scaled by the data magnitude); Float64 iteration counts must match,
Float32 may differ by two sweeps because its stopping test compares a
rounding-level change with `tol`. Data use four non-Gaussian sources so the
problem is identifiable. Warning categories, messages, and occurrence order
are compared exactly.

From the family directory, run `python tests/fastica/parity.py --named` after
compiling the driver. This adds eight cases against pandas DataFrame inputs in
the pinned scikit-learn implementation. The cases compare training sources
at the same numerical tolerances and check held-out projections and exact
input and output names after a native archive round trip.
