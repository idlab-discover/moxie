# Decision trees (`moxie.tree`, mirrors `sklearn.tree`)

`DecisionTreeClassifier`, `DecisionTreeRegressor`, `ExtraTreeClassifier` and
`ExtraTreeRegressor` are compile-time specializations of one native
`BaseDecisionTree`. They take dense CPU NuMojo feature matrices with a static
`feature_dtype` of `DType.float32` (default) or `DType.float64` (strided views
and NaNs accepted), or a `TreeTable` of Float32 numeric and string categorical
columns. Regression targets and sample weights are Float64. Classifier labels
are Float64 (default), Int64, Float32 or strings. All sklearn criteria,
both splitters, missing-value routing, native categorical splits, monotonic
constraints, cost-complexity pruning and the text / DOT / plot exporters are
implemented. Sparse input and `decision_path` are not.

## Public API

| Name | Status | Notes |
| --- | --- | --- |
| `BaseDecisionTree` | implemented | `BaseDecisionTree[classifier, extra, label_dtype, string_labels, feature_dtype]`; the four estimators are aliases of it. No Python ABC. |
| `DecisionTreeClassifier` | implemented | `criterion="gini"` (or `"entropy"`, `"log_loss"`), `splitter="best"`. `DecisionTreeClassifier[label_dtype=..., string_labels=..., feature_dtype=...]`. |
| `DecisionTreeRegressor` | implemented | `"squared_error"` (`"friedman_mse"` alias normalized at construction), `"absolute_error"`, `"poisson"`. |
| `ExtraTreeClassifier` | implemented | Random splitter, `max_features="sqrt"`. |
| `ExtraTreeRegressor` | implemented | Random splitter, `max_features=1.0`. |
| `export_text` | implemented | Returns a `String`; categorical nodes show category sets (extension). Custom `class_names` for multioutput classifiers raise. |
| `export_graphviz` | partial | Returns a DOT `String` (no `out_file`). No `class_names=True`; colors are `#RRGGBB` strings via `fill_colors`. |
| `plot_tree` | partial | Returns a standalone SVG `String` with a native layout; no Matplotlib `ax` / artists. |

Methods on all four estimators: `fit`, `predict`, `apply`, `score`,
`get_depth`, `get_n_leaves`, `cost_complexity_pruning_path`,
`get_params` / `set_params`, `get_feature_importances()`; classifiers add
`predict_proba` and `predict_log_proba`. `decision_path`,
`get_metadata_routing`, `set_fit_request` and `set_score_request` are not
provided.

Mojo-only exports: `TreeParams` (configuration record), `TreeTable`,
`TreeColumn`, `StringColumn` (mixed tables), `PreparedTreeInput`,
`TreeInputEncoder` (reusable fit encoding for ensembles), the capability
traits `DecisionTreeClassifierAPI`, `DecisionTreeRegressorAPI`,
`DenseDecisionTreeClassifierAPI`, `DenseDecisionTreeRegressorAPI`,
`TreeInspection`, `DenseTreeInspection`, and `export_treelite` (Treelite v4
export through the Balsa codec).

## Usage

```mojo
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.tree import DecisionTreeClassifier, export_text, plot_tree

var model = DecisionTreeClassifier(max_depth=3, random_state=0)
_ = model.fit(X, y)                       # X: NDArray[float32], y: NDArray[float64]
var proba = model.predict_proba(X)        # List of (n_samples, n_classes) matrices
print(export_text(model))
var svg = plot_tree(model, filled=True, rounded=True, max_depth=3)

var pipeline = make_pipeline(
    StandardScaler(),
    DecisionTreeClassifier[feature_dtype=DType.float64](),
)
```

Categorical string features and string labels:

```mojo
from moxie.utils.multiclass import StringTarget
from moxie.utils._categorical import categorical_column
from moxie.tree import DecisionTreeClassifier, TreeTable, TreeColumn

var colors: List[Optional[String]] = [String("red"), String("blue"), String("red")]
var X = TreeTable([TreeColumn(categorical_column(colors))],
                  feature_names=Optional[List[String]](["color"]))
var y = StringTarget(["warm", "cool", "warm"])
var model = DecisionTreeClassifier[string_labels=True](
    categorical_features="from_dtype", random_state=0)
_ = model.fit(X, y)
var prediction = model.predict(X)         # StringTarget: warm, cool, warm
```

## Differences from scikit-learn

- `fit` and `set_params` mutate in place and return a mutable borrow.
  `get_params()` returns a typed `TreeParams` record (also the `params` field);
  edit it and pass it back to `set_params`. `clone` copies configuration only;
  `copy()` is an independent fitted snapshot. See [interfaces](interfaces.md).
- Parameter types: `min_samples_split` / `min_samples_leaf` are
  `SampleCount = Variant[Int, Float64]`; `max_features` is
  `FeatureCount = Variant[Int, Float64, String, NoneType]`; `max_depth`,
  `max_leaf_nodes` and `random_state` are `Optional[Int]`; `class_weight` is
  `NoneType()`, `"balanced"`, a `Dict[Label, Float64]` or a list of them;
  `categorical_features` accepts indices, a Bool mask, column names or
  `"from_dtype"`.
- `predict_proba`, `predict_log_proba`, `classes_` and `n_classes_` are always
  per-output lists, even for one output, so the return type is static.
- Float64 feature specializations convert numeric features to Float32 before
  splitting (like sklearn); categorical identities keep full precision.
  Int64 labels never pass through Float64.
- `random_state=None` uses a fresh entropy-seeded native state per fit, not
  NumPy's global RNG. `fit_with_random_state(X, y, rng, weights)` takes a
  caller-owned stream (each tree draws one seed from it).
- `feature_names_in_` comes from a named `TreeTable`; named/unnamed
  transitions do not warn. No Python warnings are emitted (e.g. the
  `friedman_mse` FutureWarning).
- Categorical splits follow the pinned `categorical_features` contract: best
  splitter uses target-mean ordering with up to 256 categories and supports
  single-output regression and binary classification; random splitter supports
  up to 2^24 categories and multiclass / multioutput. Unknown categories follow
  the missing branch. String categories come in through `TreeTable` instead of
  a dataframe.
- `export_graphviz` and `plot_tree` return strings instead of writing files or
  drawing with Matplotlib; decimals use fixed notation (no scientific notation,
  no 32-byte truncation). Categorical nodes show category sets in all three
  exporters, so reports for categorical trees are not byte-identical to sklearn.
- `export_treelite(tree)` (no sklearn equivalent) returns a
  `balsa.Model[DType.float64]`; save it with `balsa.save(model, path)`. Output
  matches `treelite.sklearn.import_model` for the tree wrapped as a one-tree
  forest. Categorical splits and one-class classifiers raise. NaN inputs follow
  Treelite's `default_left=True`, which can differ from sklearn's learned
  missing direction.
- `prepare_fit` / `fit_prepared` / `predict_encoded` / `apply_encoded` let
  ensembles validate and encode once and build many members (the equivalent
  of sklearn's private `_fit(..., check_input=False)`).
- `tree_` is a native `TreeData` record: parallel-array snapshots via methods
  (`children_left()`, `threshold()`, `missing_go_to_left()`, ...),
  `n_leaves()` and `compute_node_depths()` (root depth 1). Leaves use
  `split_kind=-1`. Python pickle hooks are not provided.
- `cost_complexity_pruning_path` returns a typed `PruningPath` record
  (`ccp_alphas`, `impurities`).

## Known gaps and numerical limits

- `decision_path` (CSR output) and sparse CSR/CSC input are not implemented;
  nothing is densified implicitly.
- No metadata routing requests and no persistence schema; weighted fit and
  score must be called directly.
- Labels: only Int64, Float32, Float64 (finite, integral) and strings; no mixed
  or object labels.
- `criterion="absolute_error"` rejects categorical features and nonpositive
  total sample weight (the reference median is undefined there). All-zero
  sample weights raise for every criterion.
- Monotonic constraints require a single output, at most two classes, and zero
  signs on categorical columns.
- Classification `score` rejects multiclass-multioutput targets, as in sklearn.
- Float64 accumulations agree with sklearn to about 2e-12 on the tested
  fixtures; leaf IDs and class predictions match exactly there. Large or
  adversarial inputs are not separately verified.

## Internal structure

Code lives in `src/moxie/tree/`: `_classes.mojo` (estimators, `TreeParams`,
encoders, prepared inputs), `_extra_classes.mojo`, `_criterion.mojo`,
`_splitter.mojo` / `_partitioner.mojo`, `_builders.mojo` (depth-first,
best-first, pruning), `_tree.mojo` and `_records.mojo` (node storage,
`TreeData`, tables) and `_export.mojo` (text, DOT, SVG, Treelite). Forests
and boosting live in [ensemble](ensemble.md).

## Notebooks

- [plot_cost_complexity_pruning.ipynb](../notebooks/tree/plot_cost_complexity_pruning.ipynb)
- [plot_tree_regression.ipynb](../notebooks/tree/plot_tree_regression.ipynb)
- [plot_unveil_tree_structure.ipynb](../notebooks/tree/plot_unveil_tree_structure.ipynb)
