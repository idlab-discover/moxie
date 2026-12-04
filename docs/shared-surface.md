# Shared surface

Modules used across estimator families: `sklearn.base`, `sklearn.utils`,
`sklearn.exceptions`, `sklearn.datasets`, `sklearn.inspection`, plus Moxie's
shared label, random-state, categorical-column and special-function engines.
Estimator traits and metadata routing are specified in
[interfaces.md](interfaces.md); metrics are in [metrics.md](metrics.md).

## `sklearn.base`

| Reference | Moxie |
| --- | --- |
| `BaseEstimator`, `clone` | `moxie.base.BaseEstimator`, `clone[E](estimator)`. Typed `Params`; no `safe=False` deep-copy fallback, no repr |
| `ClassifierMixin`, `RegressorMixin` | Traits of the same name; `score` is accuracy / R2 with optional typed weights |
| `ClusterMixin`, `DensityMixin`, `OutlierMixin`, `TransformerMixin` | Traits of the same name. `fit_transform` is the separate `FitTransformer` trait; `OutlierMixin` has no default `fit_predict`; `set_output` is `ConfigurableTransformOutput` |
| `is_classifier`, `is_regressor`, `is_outlier_detector`, `is_clusterer` | Same names in `moxie.base`; compile-time trait queries. Supervised Pipeline forwards its final step's classifier/regressor identity |
| `__sklearn_tags__`, `get_tags` | Optional `EstimatorTagsProvider`; covers input ranks and target tags only |
| `OneToOneFeatureMixin`, `ClassNamePrefixFeaturesOutMixin` | Each estimator implements `get_feature_names_out` (`moxie.utils.validation.FeatureNamesOut`) |
| `MetaEstimatorMixin`, `MultiOutputMixin`, `BiclusterMixin` | Not provided (`TargetTags.multi_output` carries the flag where implemented) |

## Exceptions and warnings

There are no exception or warning classes. Errors are Mojo `Error` values
whose message starts with the Python class name: `NotFittedError:`,
`ValueError:`, `UnsetMetadataPassedError:`, `NotImplementedError:`, ... .
Warnings (`ConvergenceWarning`, `UndefinedMetricWarning`, ...) are either
recorded as `moxie.warnings.FitWarning` values on estimators that opt in (see
[interfaces.md](interfaces.md#fit-warnings-moxiewarnings)) or printed to stderr
with the category as prefix. There is no process-wide warning filter.

## `sklearn.utils`

The `moxie.utils` package exports `FittedState`, `check_is_fitted`
and `check_random_state`.

| Reference | Moxie |
| --- | --- |
| `check_is_fitted(estimator, *, msg=None)` | `moxie.utils.check_is_fitted`. Uses `__sklearn_is_fitted__`; every literal `%(name)s` in `msg` becomes the estimator name. No `attributes` or `all_or_any` |
| `validate_data`, `_check_n_features`, `_check_feature_names`, `_check_feature_names_in` | `moxie.utils.validation` (`FittedState` and free functions; see [interfaces.md](interfaces.md)) |
| `check_consistent_length` | `moxie.utils.validation.check_consistent_length(*lengths: Int)` |
| `check_random_state` | `moxie.utils.check_random_state`; see [random state](#random-state-moxieutils_random) |
| `multiclass.type_of_target`, `check_classification_targets` | `moxie.utils.multiclass`; see [labels](#labels-moxieutilsmulticlass) |
| `random.sample_without_replacement` | `RandomState.sample_without_replacement` |
| `extmath` row norms, axis sums | `moxie.utils.extmath.row_squared_norms`, `sum_axis2d` (see [numerics.md](numerics.md)) |
| `check_array`, `check_X_y`, `column_or_1d`, `check_scalar`, `assert_all_finite`, `as_float_array` | Not public; each estimator validates its typed inputs |
| `compute_class_weight`, `compute_sample_weight` | Not public; family-private implementations |
| `shuffle`, `resample`, `_safe_indexing`, `gen_batches`, `gen_even_slices` | Not provided; `RandomState.permutation` / `shuffle` give the index stream |
| `unique_labels`, `is_multilabel`, `class_distribution` | Not public; `encode_column` and `type_of_target` cover the internal needs |
| `Bunch`, `all_estimators`, `estimator_html_repr`, `murmurhash3_32`, `parallel`, `sparsefuncs`, `estimator_checks` | Not provided |

## Random state (`moxie.utils._random`)

`RandomState(seed)` (seed 0 through 2**32-1) implements NumPy's legacy
MT19937 `RandomState`, not the `Generator` API. Seeded integer and uniform
streams match NumPy exactly; normal-based draws match to libm rounding.
Draw methods mutate the receiver; `.copy()` snapshots the full state
(624 words, position, cached normal).

| Method | Contract |
| --- | --- |
| `next_uint32()`, `random_sample()`, `uniform(low=0, high=1)` | Raw word; Float64 in [0, 1) with NumPy's 53-bit construction |
| `randint(high)`, `randint(low, high)` | Native `Int`, high excluded |
| `standard_normal()`, `normal(loc=0, scale=1)` | Polar method with cached second value |
| `standard_gamma(shape)`, `gamma(shape, scale=1)` | Legacy gamma; shares the normal cache; parameters must be finite and nonnegative |
| `poisson(lam=1)`, `binomial(n, p)` | Legacy multiplication/PTRS and inversion/BTPE |
| `categorical(p)`, `multinomial(n, p, size=1)` | `p` is a rank-one Float64 `NDArray`; multinomial returns `(size, classes)` Int64 |
| `choice(a, size=1, replace=True)`, `choice(a, p, ...)` | `a` is an `Int` population or a numeric vector; always returns a `(size,)` vector |
| `shuffle(x)`, `permutation(n)`, `permutation(x)` | Rank one or two along axis 0; shuffle mutates, permutation copies |
| `sample_without_replacement(n_population, n_samples, method="auto")` | sklearn's `auto`, `tracking_selection`, `pool`, `reservoir_sampling` with the same draw order |
| `multivariate_normal(mean, cov, size=1, tol=1e-8, check_valid="raise")` | Float64 `(size, features)`; covariance factor from `moxie._linalg.svd` |

Differences from NumPy: `size` is a single `Int` and results keep the leading
sample dimension (no scalar result for omitted size); array-valued
distribution parameters are not supported; NaN or infinite parameters raise
instead of propagating. `multivariate_normal` defaults to
`check_valid="raise"` (NumPy warns); `"warn"` prints
`RuntimeWarning: covariance is not symmetric positive-semidefinite.` and
continues as NumPy does. Its samples are reproducible but not equal to NumPy's
because the SVD bases and signs differ (Jacobi vs LAPACK). Sparse
`_random_choice_csc` is not provided. Invalid arguments raise `ValueError:`.
NumPy-compatible arithmetic requires building consumers with
`--fp-mode=contract=off` (the notebook harness does).

**Normalizing `random_state`.** `check_random_state` returns a move-only
`RandomStateHandle`; access the generator as `rng[]`:

| Argument | Behavior |
| --- | --- |
| omitted or `None` | Exclusive lease on a process-wide MT19937 stream; advances across calls |
| `Int` | Fresh owned state each call (repeats the seed's sequence) |
| `mut RandomState` | Borrows the caller's state and advances it |
| `Optional[Int]` | Seed if present, otherwise the process stream |

```mojo
from moxie.utils._random import RandomState, check_random_state, seed_global_random_state

seed_global_random_state(42)          # reset the process stream
with check_random_state(42) as rng:
    print(rng[].standard_normal())
var shared = RandomState(0)
with check_random_state(shared) as rng:
    print(rng[].random_sample())      # advances `shared`
```

The process stream is seeded once from a monotonic clock, not OS entropy.
Nested or concurrent leases and reseeding during a lease raise
`RuntimeError:`; pass the active `rng[]` down to nested algorithms. Estimators
configured with an integer construct a fresh `RandomState` wherever
scikit-learn calls `check_random_state(integer)`; with a mutable state they
borrow it, so repeated calls advance it.

Other primitives: `our_rand_r(mut state: UInt32) -> UInt32` is sklearn's
XorShift step for tree and solver streams (the caller owns the state; do not
assign the return value back). `NativeRandom(seed).step()` wraps the stdlib
Philox generator for streams that need no NumPy compatibility.
`entropy_state()` returns a clock-seeded `RandomState`.

## Labels (`moxie.utils.multiclass`)

Class-domain encoding shared by classifiers and splitters; not a public
`LabelEncoder`. Numeric targets are NuMojo `NDArray` of `bool`, `int32`,
`int64`, `float32` or `float64`, rank one or two. String targets use
`StringTarget(values)` or `StringTarget(values, rows, columns)` (row-major),
with `get`, `set`, `rows`, `columns`, `rank`, `values`.

```mojo
from moxie.utils.multiclass import StringTarget, encode_column

var encoded = encode_column(StringTarget(["z", "a", "z"]))
# encoded.classes == ["a", "z"]; encoded.index.inverse == [1, 0, 1]
var restored = encoded.decode(encoded.index.inverse)
```

- `type_of_target(y)` returns sklearn's dense kinds: `binary`, `multiclass`,
  `continuous`, their `-multioutput` forms, `multilabel-indicator`, `unknown`.
  `check_classification_targets(y)` rejects continuous and unknown.
- `encode_column(y, column=0, *, classification=True)` returns
  `NumericEncoding[dtype]` or `StringEncoding`: sorted unique `classes` and a
  `LabelIndex` with Int64 `inverse`, `counts`, `first_indices` and
  `appearance_order`; `index.first_seen_codes()` gives codes in
  first-appearance order. Rank-two targets are encoded one column at a time.
- `encoding.encode(y, column=0)` maps into the existing domain and rejects
  unseen labels; `encoding.decode(codes)` returns the original dtype or a
  `StringTarget`.
- `owned_target(y)` makes a compact independent copy.
- Group identifiers: `encode_column(groups, classification=False)`; fractional
  values stay distinct.

NaN or infinite labels raise. Python objects, bytes, mixed types, null,
sparse or ragged targets are not supported. Strings compare by UTF-8 bytes
without normalization.

## Categorical feature columns (`moxie.utils._categorical`)

Nullable categorical storage for feature columns, used by `ColumnTable` and
categorical transformers (see [compose.md](compose.md),
[preprocessing.md](preprocessing.md)). scikit-learn has no such class; category
identity, sorting and validation follow `sklearn/utils/_encode.py`.

```mojo
from moxie.utils._categorical import categorical_column

var cells: List[Optional[String]] = [
    Optional[String]("blue"), None, Optional[String]("amber"),
]
var color = categorical_column(cells)   # dictionary ["amber", "blue"], codes [1, -1, 0]
var mask = color.missing_mask()         # rank-one Bool NDArray
```

- `categorical_column(List[Optional[String]])` or
  `categorical_column(NDArray[bool|int64|float32|float64], missing=None)`
  infers a sorted dictionary. For numeric input, NaN and masked cells are
  missing; unmasked infinities raise.
- Fixed dictionaries: `StringCategories(values)` (caller order) or
  `NumericCategories[dtype](values)` (finite, sorted, unique), then
  `CategoricalColumn[Domain].from_values(domain, values)` (unknown values raise)
  or `CategoricalColumn(domain, codes)` with Int64 codes, `-1` for missing.
- Accessors return independent copies: `rows()`, `domain()` (`size`, `get`,
  `find` returning `-1` if absent, `values`), `codes()`, `get(row)`,
  `values()`, `missing_mask()`, `take(indices)`; `set(row, value)` mutates one
  cell.

Missing values are excluded from the dictionary and coded `-1` (scikit-learn
includes missing sentinels in its category arrays). Python `None`, NaN and
`pandas.NA` are not distinguished; mixed-type columns, ordered categories and
dtype promotion are not supported.

## Special functions (`moxie._special`)

Scalar CPU functions replacing the `scipy.special` calls estimators need:

| Function | Notes |
| --- | --- |
| `gammainc(a, x)` (Float64 and Float32), `gammaincc`, `gammaincinv(a, p)`, `gammainccinv(a, q)` | Regularized incomplete gamma P, Q and inverses; `chi2.ppf(p, k) = 2*gammaincinv(k/2, p)` |
| `digamma(x)`, `gammaln(x)`, `betaln(a, b)` | Special values follow SciPy (poles give inf or NaN) |
| `bessel_kv(nu, x)`, `bessel_kv_scaled(nu, x)` | SciPy `kv` and `kve` |

The incomplete gamma and Bessel functions raise `moxie._linalg.NumericalError`
(kinds `domain`, `nonfinite_input`, `nonfinite_output`, `nonconvergence`)
where SciPy returns NaN, for example `x < 0`. Accuracy is within about 1e-11
relative of SciPy/mpmath for incomplete gamma (Float64) and about 1e-13 for
Bessel. Known limit: `gammaincc` for tiny shapes (`a < 5e-7`, `x <= 1`) has
only absolute accuracy near 1e-16. `betaln` lacks SciPy's asymptotic branch
for `a > 1e6 b`. There is no broadcasting, complex input or log-space variant.

## `sklearn.datasets`, `sklearn.inspection`, configuration

There is no `moxie.datasets` or `moxie.inspection` module. Loaders,
generators, svmlight I/O, fetchers, `permutation_importance`,
`partial_dependence` and the inspection displays are not provided; notebooks
load data in Python and pass NumPy files to Mojo. Forest and tree impurity
importances are estimator attributes. `get_config`, `set_config`,
`config_context`, `show_versions` and `sklearn.callback` have no native
equivalent. `IterativeImputer` is imported directly from `moxie.impute`
without an experimental enablement import.
