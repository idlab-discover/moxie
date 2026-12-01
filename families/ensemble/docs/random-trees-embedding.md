# Dense RandomTreesEmbedding

`RandomTreesEmbedding` fits unbootstrapped extra trees with one randomly
selected feature per split and uniform random regression targets. Each tree
contributes one Float64 indicator column per leaf observed in the training
rows. Columns are ordered first by tree index, then by leaf ID. `apply`
returns an Int64 matrix with shape `(n_samples, n_estimators)`.

```mojo
from moxie.ensemble import RandomTreesEmbedding
from numojo import NDArray

def embed(X: NDArray[DType.float64]) raises -> NDArray[DType.float64]:
    var model = RandomTreesEmbedding(16, sparse_output=False, random_state=42)
    return model.fit_transform(X)
```

- Use `RandomTreesEmbedding[DType.float32]` for Float32 features. Both
  specializations accept strided arrays and numeric `ColumnTable` inputs.
  Fitting on a table saves its column names and checks their order on named
  inference. `get_feature_names_out` yields `randomtreesembedding_{tree}_{leaf}`.
- The optional Float64 target is ignored. Supply a Float64 vector as
  `sample_weight` to weight splits. Integer seeds follow scikit-learn's
  independent target and forest seed draws. `fit_with_random_state(X, rng)`
  borrows a caller's RNG for both draws and advances it in place.
- `get_params()` returns the typed `RandomTreesEmbedding.Params` record. For nullable fields
  in keyword updates, use `Optional[Int]()` to clear a parameter and
  `Optional[Int](value)` to set one. Clone copies configuration and output
  selection. A fitted copy retains its own fitted state. Output names describe
  the current fitted encoder until the next successful fit.
- Warm starts keep prior trees and refit the encoder on the new training
  rows. When a prediction reaches a leaf absent from those rows, the encoder
  raises for the unknown category. Warm-start fits require a consistent
  feature count and consistent names when both fits supply them.
- `estimator_()`, `estimators_()`, and `estimators_samples_()` follow the
  forest inspection convention. Access members by integer index or iterate
  through `estimators_()`. `one_hot_encoder_` uses Moxie's typed Int64
  categorical columns.
- The array-returning methods have a fixed return type. Use
  `transform_table` and `fit_transform_table` for named output, or select
  `"default"` or `"table"` with `set_output` and call the corresponding
  `*_output` method with a matrix input. Weighted fit and fit-transform
  implement native capabilities for composition.
- Nonzero `n_jobs` values use serial tree building. `verbose > 1` prints
  member progress. Infinity handling follows the shared tree encoder.

The scikit-learn default `sparse_output=True` raises at fit. Sparse input,
sparse output, and sparse `decision_path` follow the existing family deferral.

Run `python families/ensemble/tools/check.py random-trees-embedding` with
the locked toolchain and the pinned family oracle, with pandas available on
the oracle's import path for the named-input fixture. The parity check requires
exact leaf indices, embeddings, feature names, member seeds, and sample
indices. Feature importances use an absolute tolerance of `1e-14` for
floating-point impurity accumulation and normalization.
