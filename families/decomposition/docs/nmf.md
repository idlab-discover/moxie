# Dense NMF and MiniBatchNMF

`from moxie.decomposition import NMF, MiniBatchNMF, non_negative_factorization`
factorizes dense non-negative Float32/Float64 input as `X ~ W H`, following
local scikit-learn `sklearn/decomposition/_nmf.py` and `_cdnmf_fast.pyx` at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b`.

```mojo
var nmf = NMF(n_components=2, init=Optional[String]("nndsvda"), random_state=0)
var W = nmf.fit_transform(X)        # (n_samples, 2), H = nmf.components_.value()
```

See [the example](../examples/nmf.mojo).

## API

Constructor names/defaults follow sklearn. Tagged alternatives use Variants:
`n_components: NMFComponents` (int, `"auto"` default, or `NoneType()`),
`beta_loss: BetaLoss` (`"frobenius"`, `"kullback-leibler"`, `"itakura-saito"`
or a Float64), `alpha_H: AlphaH` (Float64 or `"same"`); `init` is
`Optional[String]` (`random`, `nndsvd`, `nndsvda`, `nndsvdar`, `custom`).
NMF adds `solver` (`"cd"` Frobenius only, `"mu"` any beta) and `shuffle`;
MiniBatchNMF adds `batch_size=1024`, `max_no_improvement=10`,
`forget_factor=0.7`, `fresh_restarts=False`, `fresh_restarts_max_iter=30`,
`transform_max_iter=None`.
Learned: `components_`, `n_components_`, `reconstruction_err_`, `n_iter_`,
`n_features_in_` (plus `n_steps_` for MiniBatchNMF).
Methods: `fit`, `fit(X, W=..., H=...)`, `fit_transform(X)` and
`fit_transform(X, W, H)` (custom init),
`transform` (solve W with H fixed), `inverse_transform`, MiniBatchNMF
`partial_fit(X)`/`partial_fit(X, W, H)`, `get_feature_names_out`, typed
`get_params`/`set_params` (`NMFParams`, `MiniBatchNMFParams`), clone. The typed
records cover every setting; the named keyword `set_params` overloads cover a
subset (NMF omits `verbose`; MiniBatchNMF covers `n_components`, `init`,
`batch_size`, `beta_loss`, `tol`, `max_iter`, `forget_factor`,
`fresh_restarts` and `random_state`), so use the record for the rest.
`random_state` is an integer or None; NumPy `RandomState` objects are not
accepted. The `fit` overload takes typed optional factor arrays. Both
factors are required for `init="custom"`. Native training resolves an automatic
rank from H and checks W against it before any solver runs. Pinned sklearn
validates the factors individually at automatic rank and can discover a
mismatch later in the solver. As in sklearn, the first `partial_fit`
accepts zeros under `beta_loss <= 0` and ordinary `fit` rejects them.
For both estimators, `inverse_transform` accepts a dense coefficient matrix
with zero rows and `n_components_` columns and returns shape
`(0, n_features_in_)` in the estimator dtype. The native inverse requires a
finite rank-2 matrix. Empty reconstruction bypasses the runtime NuMojo
matrix-product kernel, which would launch row-parallel work with zero rows.
`non_negative_factorization` returns the factors and iteration count as
`NMFResult.W`, `H` and `n_iter`. It supports `update_H=False`.

`MiniBatchNMF.copy()` preserves fitted components, online accumulators and
diagnostics in an independent estimator. Use `clone(model)` to start unfitted
with the same configuration. Ordinary `fit` and `fit_transform` replace
the online state on success. A rejected refit preserves the learned state
and its fit-time settings for inference and continued updates.

Reference behaviors reproduced: per-call re-seeding from `random_state` for
initialization, NNDSVD SVD and coordinate-descent shuffles; data-shape scaled
L1/L2 regularization; float32-eps guards in the divergences; the error check
every 10 MU iterations; mini-batch EWA cost / no-improvement / H-change
convergence and in-place W row updates; and, for KL with a fixed H
(`transform`, `update_H=False`), the reference's cached H row sums that its
in-place `denominator += l1_reg_W` grows each iteration. The native API accepts
`verbose` as a configuration value only. See the
[family scope](scope.md) for unsupported inputs and Python-specific features.

## Fit warnings

Read `fit_warnings` after `fit`, `fit_transform` or `partial_fit`, or on
the functional result. Each record carries the scikit-learn category and
message. Diagnostics cover MU with explicit `nndsvd` in NMF, ignored initial
factors, and iteration limits. As in scikit-learn, a fit reports a convergence
warning when its counted iterations equal `max_iter` and `tol > 0`. In
MiniBatchNMF this can happen when stopping partway through the final epoch.

Each successful fit or partial fit replaces the records. Clones start with an
empty list. The read-only `transform` preserves fit diagnostics. To inspect
warnings from a fixed-H solve, call
`non_negative_factorization(..., update_H=False)` with the fitted factors and
equivalent settings and read the result's `fit_warnings`.

## Validation

`tests/nmf/parity.py` runs 176 cases against the pinned source; its Cython kernel
`_cdnmf_fast.pyx` is compiled from the pinned file for the comparison.
Coverage: tall/wide/square shapes with exact zeros, all inits, cd with
shuffle and L1/L2 mixes, truncated `max_iter`, MU with Frobenius, KL,
IS, beta 0.5/1.5/3, custom W/H, `update_H=False` for both solvers,
MiniBatchNMF with several batch sizes, KL/IS, fresh restarts, regularization
and partial_fit, in Float64 and Float32. Both estimators are checked through
the `fit` keyword overload, including custom and ignored factors. Native
contracts cover mismatched ranks and a rejected refit followed by inference
and another online update. The inverse checks compare reconstructed
values and exact zero-row output shapes, including after a model round trip
through serialization. W, H, transforms, reconstructions and errors are
compared directly with tolerance 1e-7 (Float64) and 3e-3 (Float32), scaled by
the data magnitude; Float64 iteration/step counts must match exactly, Float32
may differ by up to 10 (rounding-level stopping decisions). Warning categories,
messages and order must match exactly in both dtypes.
