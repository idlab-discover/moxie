# Dense splitter scope

Concrete APIs: KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold,
ShuffleSplit, GroupShuffleSplit, StratifiedShuffleSplit, RepeatedKFold,
RepeatedStratifiedKFold, TimeSeriesSplit, LeaveOneOut, LeavePOut,
LeaveOneGroupOut, LeavePGroupsOut, PredefinedSplit, check_cv and train_test_split.
BaseCrossValidator and BaseShuffleSplit are native traits. They are assembled
into the family API from this child; the parent owns the index contracts.

## Native calls

Splitters accept the sample count (`split(n_samples, y=..., groups=...)`). The
cursor's `next()` returns an owned `Optional[IndexSplit]`; `None` indicates
exhaustion. `get_n_splits` preserves reference defaults, including
GroupShuffleSplit's five iterations. Stratification counts classes in
first-occurrence order for StratifiedKFold and sorted-label order for
StratifiedShuffleSplit/StratifiedGroupKFold.

Custom CV adapters can import `select_rows` from `moxie.model_selection`.
It supports rank-one and rank-two NuMojo arrays and lists of copyable elements.
Pass a rank-one Int64 `IndexArray` of nonnegative row coordinates. The result
owns its data and preserves row order, duplicates, array dtype, and trailing
shape. Empty index arrays select zero rows. For pairwise CV adapters,
`select_rows(X, indices, columns=train)` requires a square rank-two input and
copies the block in the supplied row and column order. It validates both index
arrays and preserves dtype, duplicates, and empty axes.

## Labels and groups

Rank-one Int64 `IndexArray` labels and groups keep their original signatures.
Boolean, Int32, Float32, and Float64 NuMojo arrays and String labels are accepted
through implicit conversion to `SplitLabels`, including for `check_cv`,
`groups=` and `train_test_split(stratify=...)`. Encoding comes from the shared
`moxie.utils.multiclass` owner (`src/moxie/utils/multiclass.mojo`). Splitters see labels only through
equality, sorted order and first appearance, so `SplitLabels` passes sorted-rank
Int64 codes to the same Int64 implementations and the folds match sklearn exactly.

```mojo
var y: List[String] = ["spam", "ham", "ham", "spam"]
var folds = StratifiedKFold(2).split(4, y=y)
var groups = GroupKFold(2).split(4, groups=floats)  # NDArray[DType.float64]
var parts = train_test_split(X, y, random_state=0, stratify=y)
```

Validation follows each reference splitter. StratifiedKFold,
RepeatedStratifiedKFold and StratifiedGroupKFold require a binary or multiclass
`type_of_target` and raise sklearn's `Supported target types` error otherwise.
StratifiedShuffleSplit and `train_test_split(stratify=...)` accept any finite
labels, including fractional floats. For a rank-two `y` they join each row with
spaces and sort those strings, matching `" ".join(row.astype(str))`; this
supports Boolean, Int32, Int64 (`SplitLabels(int_matrix)`), Float64 and String
(`SplitLabels(values, rows, columns)`) rows. `check_cv(cv, y, classifier=True)`
stratifies only binary/multiclass targets and otherwise returns KFold.
`train_test_split(X, y)` also splits `List[String]` targets into owned train and
test lists. Groups may use any supported label dtype, and fractional group IDs
stay distinct.

Language-driven differences:

- A bare list literal is not accepted as labels. It would need two implicit
  conversions, and Mojo allows one, so declare `var y: List[String] = [...]`.
- Mixing Int64 labels with non-Int64 groups (or the reverse) is supported for
  StratifiedGroupKFold. Elsewhere, wrap Int64 explicitly as `SplitLabels(codes)`.
- Splitters that ignore `y` (KFold, ShuffleSplit, GroupKFold and the other
  group splitters) take `y=None` or Int64 `y`, not `SplitLabels`.
- NaN or infinite labels and groups raise ValueError, as sklearn's
  `check_array` does.
- Groups must be rank one; sklearn's behavior with rank-two groups is
  inconsistent across splitters.
- Rank-two Float32 stratification labels raise. NumPy's float32 `str()`
  switches to scientific notation at different magnitudes than Mojo's
  formatting, so the row keys would not match. Convert to Float64.

Integer `random_state` restarts the foundation NumPy-compatible stream on each
`split`. For `random_state=None`, retain an application-owned `RandomState` and
pass it explicitly. No hidden global stream is created. KFold takes
`split(n, rng)`, StratifiedKFold `split(n, labels, rng)`, GroupKFold
`split(n, groups, rng)`; the other random splitters take
`split(n, rng, y=..., groups=...)`.

Shuffle/repeated splitters materialize all pairs when `split` is called, then
return independent copies from the cursor. Thus they consume all corresponding
RNG draws eagerly, even if the caller stops iteration early. This differs from
Python generator timing and uses O(total emitted indices) memory. Seeded full
traversals preserve exact reference order and draw consumption.

Use `SplitSize(3)` for an integer count and `SplitSize(0.25)` for a fraction.
`train_test_split(X, y, random_state=42, test_size=SplitSize(0.25))` returns
`(X_train, X_test, y_train, y_test)`; a one-array overload returns two arrays.
Float32/Float64 features and numeric targets retain dtype and rank (one or two),
including strided inputs. Outputs own contiguous row copies. An overload taking
`rng` after the input arrays advances an explicit stream.

`train_test_split(X, y, weights, random_state=42)` accepts three rank-one or
rank-two dense arrays with matching sample counts. It returns six arrays in a
statically typed tuple `(X_train, X_test, y_train, y_test, weights_train,
weights_test)`. Each pair keeps its input dtype, rank, and column count. The
three arrays share one split. Pass `stratify=SplitLabels(labels)` to stratify
the split, or pass a mutable `RandomState` as the fourth positional argument
to advance an explicit stream.

For four arrays, call `train_test_split(X, y, weights, metadata, random_state=42)`.
The return value is a typed tuple of eight owned arrays in interleaved train/test
order. Each pair retains its input dtype and shape apart from the row count.
The four arrays share one split, including when using `stratify=SplitLabels(labels)`
or passing a mutable `RandomState` after the fourth array.

For any number of mixed-dtype arrays and typed lists, first create a reusable
`TrainTestPartition` with the sample count, then apply it to each input.
This Mojo overload keeps each train/test pair statically typed.

```mojo
var split = train_test_split(n_samples=X.shape[0], random_state=42)
var X_parts = split.apply(X)
var y_parts = split.apply(y)  # For example, List[String].
var weights_parts = split.apply(weights)
var metadata_parts = split.apply(metadata)
var offsets_parts = split.apply(offsets)
```

The partition draws its indices once, using the same size, shuffle and
stratification options as the array overloads. Pass a mutable `RandomState`
after the sample count to advance an existing stream when creating the partition.
Each `apply` checks the sample count, as well as rank for arrays, and returns
two owned row selections. Lists retain their element type and use its copy
contract.
Repeated applications reuse the indices without consuming any random draws.

For a collection of any size with a common dtype, call
`train_test_split(arrays, random_state=42)` with a `List[NDArray[dtype]]`.
This overload returns a list in sklearn's interleaved train/test order. Every
array uses the same split and retains its own rank and column count. The
collection must be nonempty and its sample counts must agree. Use
`stratify=SplitLabels(labels)` to stratify the collection, or pass a mutable
`RandomState` after the collection to advance an explicit stream. Higher-rank
arrays are unsupported.

`check_cv(None)` chooses five folds; an integer chooses that fold count.
`classifier=True` with Int64 labels selects stratification. The result is a
`CheckedCV` tagged record. Explicit splitters pass through by ownership transfer;
`List[IndexSplit]` inputs produce an `IterableCV` with a deep snapshot, validated
bounds and repeatable traversal. Python metadata routing and warnings are not
implemented; rare-class warning conditions still yield the reference folds.

## Unfinished and deferred behavior

Object, mixed-type and nullable label arrays have no native counterpart.
The validation child's generic cross-validation can pass Int64 `IndexArray`
or a `SplitLabels` target, depending on the splitter overload.

Sparse matrices and sparse row slicing remain deferred. No implicit densification
is performed. Python dynamic containers, metadata routing and warning
delivery are unsupported.
Reference: sklearn `_split.py` at
`4358542a1bd39af2e7e1cbace8b9fed067473c5b` (BSD-3-Clause).

## Reproduce

From this directory:

```sh
PIXI_CACHE_DIR="$PWD/.pixi/pixi-cache" pixi run build
PIXI_CACHE_DIR="$PWD/.pixi/pixi-cache" pixi run test
PIXI_CACHE_DIR="$PWD/.pixi/pixi-cache" pixi run parity
```

The parity harness executes original pinned sklearn class/function bodies with
minimal NumPy dense/metadata adapters. It checks exact indices, not statistical
similarity: tolerance is zero. It includes shuffled ties, imbalanced/single
classes, repeated folds and train/test rounding, plus String (including numeric
strings whose lexicographic order differs from numeric order, and Unicode),
Boolean, Int32, Float32/Float64, fractional-group and rank-two row keys across
label-consuming splitters, `check_cv` dispatch, stratified `train_test_split` and
reference validation errors. `type_of_target` executes from the pinned
`sklearn/utils/multiclass.py`. Native tests cover invalid
inputs, RNG replay/advancement, ownership, cursor exhaustion, dtype and strides.
The required-export acceptance gate remains enabled. No performance claim is made.

After building the splitter tests, run the focused collection comparison with
`pixi run python tests/train_test_split_collection_parity.py builds/train_test_split_collection`.
It checks exact values, dtypes and shapes for ordered, shuffled and stratified
splits of same-dtype collections, mixed-dtype triples and quadruples, and reusable
partitions applied to six mixed-dtype arrays and a String list. It compares
consecutive splits from one random stream.
