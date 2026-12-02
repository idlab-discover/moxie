# Adapted from scikit-learn sklearn/preprocessing/_target_encoder.py,
# sklearn/preprocessing/_target_encoder_fast.pyx and the KFold/StratifiedKFold
# fold assignment of sklearn/model_selection/_split.py (revision
# 4358542a1bd39af2e7e1cbace8b9fed067473c5b); authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense TargetEncoder over typed categorical columns.

Features are Moxie `CategoricalColumn`s of one `CategoryKind` (as for the
OneHot/Ordinal encoders, through the family `_vocabulary` engine); the target
is a label container of a `LabelKind` (`NumericLabels[dtype]` or
`StringLabels`). Encodings follow `_target_encoder_fast.pyx` (m-estimate and
empirical-Bayes "auto" smoothing). `fit_transform` cross-fits on folds
from an integer fold count, native model_selection splitters or explicit
train/test pairs. Target means
and variances use NumPy's
pairwise summation order and dtype, so encodings match sklearn exactly.

Memory: fitted state is O(total categories x classes). A fit or transform
holds the result, one rows-long Int64 code vector, the numeric target (one
Float64 or Int per row), a fold vector and one training-row list; there is no
n x p code or mask table and no n x classes indicator matrix.
Explicit splits also retain their supplied index lists.
See docs/api/encoders.md.
"""
from moxie._feature_metadata import FeatureNamesOut as NativeFeatureNamesOut
from std.math import isnan
from std.utils import Variant
from numojo import NDArray, Shape, Item
from moxie._categorical import CategoricalColumn
from moxie.utils._random import RandomState, check_random_state
from moxie.base import ConfigurableTransformOutput, LabeledTransformer
from moxie.compose._table import ColumnTable
from moxie.metadata_routing import FitTransformGroupsRequestProvider, GroupsRequest
from moxie.model_selection._indices import IndexArray, IndexSplit, SplitCursor
from moxie.model_selection._split import (
    GroupKFold, GroupShuffleSplit, KFold, LeaveOneGroupOut, LeaveOneOut,
    LeavePGroupsOut, LeavePOut, PredefinedSplit, RepeatedKFold,
    RepeatedStratifiedKFold, ShuffleSplit, SplitLabels, StratifiedGroupKFold,
    StratifiedKFold, StratifiedShuffleSplit, TimeSeriesSplit,
)
from moxie.preprocessing._base import TargetPreprocessor
from moxie.preprocessing._common import (
    matrix, vector, check_fitted, check_names_length, feature_names_in,
)
from moxie.preprocessing._encoders import _EncoderCore, _table_columns
from moxie.preprocessing._label import LabelKind, NumericLabels, LabelEncoder, LabelBinarizer, _check_kind_container
from moxie.preprocessing._moments import _precision_sum
from moxie.preprocessing._scalers import _table_output_mode
from moxie.preprocessing._vocabulary import CategoryKind, StringKind
from moxie.warnings import FitWarning


# ---------------------------------------------------------------------------
# Cross-fitting folds: sklearn KFold / StratifiedKFold test-fold assignment.
#
# BaseCrossValidator.split yields, for fold f, train = rows whose fold != f and
# test = rows whose fold == f, both ascending. A fold-per-row vector is
# therefore an exact, O(n) description of every split.


def _check_kfold(n_splits: Int, shuffle: Bool, random_state: Optional[Int], n_samples: Int) raises:
    """_BaseKFold.__init__ and _BaseKFold.split checks, in sklearn's order."""
    if n_splits <= 1:
        raise Error("ValueError: k-fold cross-validation requires at least one train/test split by setting n_splits=2 or more, got n_splits=" + String(n_splits) + ".")
    if not shuffle and random_state:
        raise Error("ValueError: Setting a random_state has no effect since shuffle is False. You should leave random_state to its default (None), or set shuffle=True.")
    if n_splits > n_samples:
        raise Error("ValueError: Cannot have number of splits n_splits=" + String(n_splits) + " greater than the number of samples: n_samples=" + String(n_samples) + ".")


def _kfold(n_samples: Int, n_splits: Int, shuffle: Bool, mut rng: RandomState) raises -> List[Int]:
    var indices = vector[DType.int64](n_samples)
    for i in range(n_samples):
        indices.unsafe_set(i, Int64(i))
    if shuffle:
        rng.shuffle(indices)
    var folds = List[Int](length=n_samples, fill=0)
    var position = 0
    for f in range(n_splits):
        var size = n_samples // n_splits + Int(f < n_samples % n_splits)
        for k in range(position, position + size):
            folds[Int(indices.unsafe_get(k))] = f
        position += size
    return folds^


def kfold_test_folds(n_samples: Int, n_splits: Int, shuffle: Bool, random_state: Optional[Int]) raises -> List[Int]:
    """Test fold of each row under `KFold(n_splits, shuffle=, random_state=)`.

    An integer seeds a fresh RandomState; with shuffle, `None` draws from the
    process default stream of `moxie.utils._random`, as sklearn draws from NumPy's.
    """
    _check_kfold(n_splits, shuffle, random_state, n_samples)
    if shuffle and not random_state:
        with check_random_state() as rng:
            return _kfold(n_samples, n_splits, True, rng[])
    var rng = RandomState(random_state.value() if random_state else 0)
    return _kfold(n_samples, n_splits, shuffle, rng)


def kfold_test_folds(n_samples: Int, n_splits: Int, shuffle: Bool, mut random_state: RandomState) raises -> List[Int]:
    """KFold with a caller-owned RandomState (sklearn's RandomState instance), advanced in place."""
    _check_kfold(n_splits, shuffle, Optional[Int](0), n_samples)
    return _kfold(n_samples, n_splits, shuffle, random_state)


def _below(x: Int, i: Int, s: Int) -> Int:
    """Number of positions p in [0, x) with p % s == i."""
    return (x - i + s - 1) // s if x > i else 0


def _append_small_class_warning(
    mut warnings: List[FitWarning], smallest_class: Int, n_splits: Int,
):
    if smallest_class < n_splits:
        warnings.append(FitWarning(
            "UserWarning",
            String("The least populated class in y has only ", smallest_class,
                   " members, which is less than n_splits=", n_splits, "."),
        ))


def _stratified(
    labels: List[Int], n_splits: Int, shuffle: Bool, mut rng: RandomState,
    mut warnings: List[FitWarning],
) raises -> List[Int]:
    var n = len(labels)
    var rank = Dict[Int, Int]()
    var y = List[Int](capacity=n)
    for label in labels:
        var found = rank.get(label)
        if found:
            y.append(found.value())
        else:
            var code = len(rank)
            rank[label] = code
            y.append(code)
    var n_classes = len(rank)
    var counts = List[Int](length=n_classes, fill=0)
    for code in y:
        counts[code] += 1
    var too_small = True
    var smallest_class = n
    for count in counts:
        too_small = too_small and n_splits > count
        smallest_class = min(smallest_class, count)
    if too_small:
        raise Error("ValueError: n_splits=" + String(n_splits) + " cannot be greater than the number of members in each class.")
    _append_small_class_warning(warnings, smallest_class, n_splits)
    # Class k's fold sequence: arange(n_splits).repeat(allocation[:, k]), where
    # allocation[i][k] counts class k among sorted positions i, i+s, i+2s, ...
    var per_class = List[NDArray[DType.int64]]()
    var start = 0
    for k in range(n_classes):
        var stop = start + counts[k]
        var block = vector[DType.int64](counts[k])
        var at = 0
        for i in range(n_splits):
            var share = _below(stop, i, n_splits) - _below(start, i, n_splits)
            for _ in range(share):
                block.unsafe_set(at, Int64(i))
                at += 1
        if shuffle:
            rng.shuffle(block)
        per_class.append(block^)
        start = stop
    var seen = List[Int](length=n_classes, fill=0)
    var folds = List[Int](length=n, fill=0)
    for r in range(n):
        var k = y[r]
        folds[r] = Int(per_class[k].unsafe_get(seen[k]))
        seen[k] += 1
    return folds^


def stratified_kfold_test_folds(labels: List[Int], n_splits: Int, shuffle: Bool, random_state: Optional[Int]) raises -> List[Int]:
    """Test fold of each row under `StratifiedKFold(n_splits, shuffle=, random_state=)`.

    `labels` are any integer class codes (equal codes = equal classes). As in
    sklearn, classes are ranked by first appearance, each fold receives a
    round-robin share of the class-sorted rows, and with shuffle each class's
    fold sequence is shuffled, class by class, with one RandomState.
    """
    var warnings = List[FitWarning]()
    return _stratified_folds(labels, n_splits, shuffle, random_state, warnings)


def _stratified_folds(
    labels: List[Int], n_splits: Int, shuffle: Bool, random_state: Optional[Int],
    mut warnings: List[FitWarning],
) raises -> List[Int]:
    _check_kfold(n_splits, shuffle, random_state, len(labels))
    if shuffle and not random_state:
        with check_random_state() as rng:
            return _stratified(labels, n_splits, True, rng[], warnings)
    var rng = RandomState(random_state.value() if random_state else 0)
    return _stratified(labels, n_splits, shuffle, rng, warnings)


def stratified_kfold_test_folds(labels: List[Int], n_splits: Int, shuffle: Bool, mut random_state: RandomState) raises -> List[Int]:
    """StratifiedKFold with a caller-owned RandomState, advanced in place."""
    var warnings = List[FitWarning]()
    return _stratified_folds(labels, n_splits, shuffle, random_state, warnings)


def _stratified_folds(
    labels: List[Int], n_splits: Int, shuffle: Bool, mut random_state: RandomState,
    mut warnings: List[FitWarning],
) raises -> List[Int]:
    _check_kfold(n_splits, shuffle, Optional[Int](0), len(labels))
    return _stratified(labels, n_splits, shuffle, random_state, warnings)


def _smallest_encoded_class(codes: IndexArray) -> Int:
    # LabelEncoder produces contiguous codes starting at zero.
    var counts = List[Int]()
    for i in range(codes.size):
        var code = Int(codes.unsafe_get(i))
        while len(counts) <= code:
            counts.append(0)
        counts[code] += 1
    var smallest_class = codes.size
    for count in counts:
        smallest_class = min(smallest_class, count)
    return smallest_class


# ---------------------------------------------------------------------------
# Target statistics and encodings (_target_encoder_fast.pyx)


struct _Target(Movable):
    """Numeric target used for encoding.

    Continuous: `values` holds y. Binary: `values` holds LabelEncoder codes.
    Multiclass: `codes` holds LabelEncoder codes and class c's target is the
    one-vs-all indicator (LabelBinarizer column c; all zeros with one class).
    """
    var values: List[Float64]
    var codes: List[Int]
    var n_columns: Int  # 1, or n_classes when multiclass
    var multiclass: Bool
    var single_class: Bool

    def __init__(out self, var values: List[Float64], var codes: List[Int], n_columns: Int, multiclass: Bool, single_class: Bool):
        self.values = values^
        self.codes = codes^
        self.n_columns = n_columns
        self.multiclass = multiclass
        self.single_class = single_class

    @always_inline
    def get(self, row: Int, column: Int) -> Float64:
        if not self.multiclass:
            return self.values[row]
        if self.single_class:
            return 0.0
        return 1.0 if self.codes[row] == column else 0.0


def _mean_var[w: DType](target: _Target, column: Int, rows: List[Int], all_rows: Bool, n: Int, need_var: Bool) raises -> Tuple[Float64, Float64]:
    """NumPy `mean(y)` and `var(y)` of y[rows] in dtype `w`, widened to Float64.

    Sums and squared residuals use NumPy's pairwise tree over the gathered
    (contiguous) training vector; each quotient is formed in Float64 and
    rounded to `w`, as NumPy divides a `w` sum by its intp count.
    """
    var size = n if all_rows else len(rows)

    def values[d: DType, width: Int](i: Int) capturing -> SIMD[d, width]:
        var result = SIMD[d, width](0)
        for lane in range(width):
            var row = i + lane if all_rows else rows[i + lane]
            result[lane] = target.get(row, column).cast[d]()
        return result

    var total = _precision_sum[w, values](size, True)
    var mean = (Float64(total) / Float64(size)).cast[w]()
    var variance = Scalar[w](0)
    if need_var:
        def squares[d: DType, width: Int](i: Int) capturing -> SIMD[d, width]:
            var result = SIMD[d, width](0)
            for lane in range(width):
                var row = i + lane if all_rows else rows[i + lane]
                var delta = target.get(row, column).cast[d]() - mean.cast[d]()
                result[lane] = delta * delta
            return result

        var residual = _precision_sum[w, squares](size, True)
        variance = (Float64(residual) / Float64(size)).cast[w]()
    return (Float64(mean), Float64(variance))


def _fit_encoding(
    codes: NDArray[DType.int64], n_categories: Int, target: _Target, column: Int,
    rows: List[Int], all_rows: Bool, smooth: Optional[Float64], y_mean: Float64, y_variance: Float64,
) raises -> NDArray[DType.float64]:
    """One feature's encoding over training rows (pyx `_fit_encoding_fast[_auto_smooth]`).

    Rows coded -1 (unknown) are skipped. Accumulation is Float64 in row order.
    """
    var size = codes.size if all_rows else len(rows)
    var encoding = vector[DType.float64](n_categories)
    if smooth:
        var m = smooth.value()
        var sums = List[Float64](length=n_categories, fill=m * y_mean)
        var counts = List[Float64](length=n_categories, fill=m)
        for s in range(size):
            var row = s if all_rows else rows[s]
            var code = Int(codes.unsafe_get(row))
            if code == -1:
                continue
            sums[code] += target.get(row, column)
            counts[code] += 1.0
        for c in range(n_categories):
            encoding.unsafe_set(c, y_mean if counts[c] == 0 else sums[c] / counts[c])
        return encoding^
    var means = List[Float64](length=n_categories, fill=0.0)
    var counts = List[Int](length=n_categories, fill=0)
    var squares = List[Float64](length=n_categories, fill=0.0)
    for s in range(size):
        var row = s if all_rows else rows[s]
        var code = Int(codes.unsafe_get(row))
        if code == -1:
            continue
        counts[code] += 1
        means[code] += target.get(row, column)
    for c in range(n_categories):
        means[c] /= Float64(counts[c])
    for s in range(size):
        var row = s if all_rows else rows[s]
        var code = Int(codes.unsafe_get(row))
        if code == -1:
            continue
        var diff = target.get(row, column) - means[code]
        squares[code] += diff * diff
    for c in range(n_categories):
        var count = Float64(counts[c])
        var lam = y_variance * count / (y_variance * count + squares[c] / count)
        if isnan(lam):
            # No training rows, or zero variance with zero residuals.
            encoding.unsafe_set(c, y_mean)
        else:
            encoding.unsafe_set(c, lam * means[c] + (1 - lam) * y_mean)
    return encoding^


# ---------------------------------------------------------------------------
# TargetEncoder


comptime _COVERAGE_ERROR = "ValueError: Validation indices from `cv` must cover each sample index exactly once"


def _split_rows(indices: IndexArray) raises -> List[Int]:
    if indices.ndim != 1:
        raise Error("ValueError: TargetEncoder split indices must be rank one")
    var rows = List[Int](capacity=indices.size)
    for i in range(indices.size):
        rows.append(Int(indices[Item(i)]))
    return rows^


struct _ExplicitSplit(Copyable):
    var train: List[Int]
    var test: List[Int]

    def __init__(out self, split: IndexSplit) raises:
        self.train = _split_rows(split.train)
        self.test = _split_rows(split.test)


struct TargetEncoderSplits(Copyable, Sized):
    """A reusable snapshot of explicit train/test index pairs for TargetEncoder."""
    var _pairs: List[_ExplicitSplit]

    def __init__(out self, splits: List[IndexSplit]) raises:
        self._pairs = List[_ExplicitSplit](capacity=len(splits))
        for i in range(len(splits)):
            self._pairs.append(_ExplicitSplit(splits[i]))

    def __init__[C: SplitCursor & Deinitable](out self, var cursor: C) raises:
        """Consume a native splitter cursor and preserve its split and row order."""
        self._pairs = List[_ExplicitSplit]()
        while True:
            var next = cursor.next()
            if not next:
                break
            self._pairs.append(_ExplicitSplit(next.take()))

    def __len__(self) -> Int:
        return len(self._pairs)

    def _test_folds(self, n: Int) raises -> List[Int]:
        var folds = List[Int](length=n, fill=-1)
        for f in range(len(self)):
            ref split = self._pairs[f]
            for row in split.train:
                if row < 0 or row >= n:
                    raise Error("ValueError: TargetEncoder training index out of bounds")
            for row in split.test:
                if row < 0 or row >= n:
                    raise Error("ValueError: TargetEncoder validation index out of bounds")
                if folds[row] != -1:
                    raise Error(_COVERAGE_ERROR)
                folds[row] = f
        for fold in folds:
            if fold == -1:
                raise Error(_COVERAGE_ERROR)
        return folds^


comptime TargetEncoderCV = Variant[
    Int, KFold, StratifiedKFold, TargetEncoderSplits, type_of(None), GroupKFold, StratifiedGroupKFold,
    LeaveOneOut, LeaveOneGroupOut, PredefinedSplit, RepeatedKFold, RepeatedStratifiedKFold,
    LeavePOut, LeavePGroupsOut, ShuffleSplit, GroupShuffleSplit, StratifiedShuffleSplit, TimeSeriesSplit,
]
comptime _CVUpdate = Variant[
    Int, KFold, StratifiedKFold, TargetEncoderSplits, type_of(None), NoneType, GroupKFold, StratifiedGroupKFold,
    LeaveOneOut, LeaveOneGroupOut, PredefinedSplit, RepeatedKFold, RepeatedStratifiedKFold,
    LeavePOut, LeavePGroupsOut, ShuffleSplit, GroupShuffleSplit, StratifiedShuffleSplit, TimeSeriesSplit,
]


def _test_fold_assignments[C: SplitCursor & Deinitable](var cursor: C, n: Int) raises -> List[Int]:
    # These splitters yield ascending complementary training rows.
    var assignments = List[Int](length=n, fill=-1)
    var fold = 0
    while True:
        var next = cursor.next()
        if not next:
            break
        var split = next.take()
        for i in range(split.test.size):
            assignments[Int(split.test[Item(i)])] = fold
        fold += 1
    return assignments^


@fieldwise_init
struct TargetEncoderParams[K: CategoryKind](Copyable):
    var categories: Optional[List[List[Optional[Self.K.Domain.Value]]]]
    var target_type: String
    var smooth: Optional[Float64]
    var cv: TargetEncoderCV
    var shuffle: Optional[Bool]
    var random_state: Optional[Int]


struct TargetEncoder[
    K: CategoryKind = StringKind, Y: LabelKind = NumericLabels[DType.float64],
    L: Copyable & Deinitable = Y.Labels,
](
    TargetPreprocessor, FitTransformGroupsRequestProvider, LabeledTransformer,
    ConfigurableTransformOutput, NativeFeatureNamesOut, Copyable,
):
    """Encode categories by shrunk target means; Float64 output.

    `K` is the feature kind (as for OneHotEncoder) and `Y` the target label
    kind: `NumericLabels[Float64/Float32/Int64]` (any target type) or
    `StringLabels` (binary/multiclass). `L` is Y's container and must stay at
    its default. `smooth=None` is sklearn's "auto"; `shuffle=None` and
    `random_state=None` are its "deprecated" defaults (shuffle, unseeded).
    """
    comptime Params = TargetEncoderParams[Self.K]
    comptime Input = List[CategoricalColumn[Self.K.Domain]]
    comptime Target = Self.L
    comptime Transformed = NDArray[DType.float64]
    comptime FitTransformGroups = SplitLabels
    comptime LabeledOutput = ColumnTable[DType.float64]
    comptime TransformOutput = Variant[Self.Transformed, Self.LabeledOutput]
    comptime TargetMean = Variant[Float64, NDArray[DType.float64]]
    var _table_output: Bool
    var categories: Optional[List[List[Optional[Self.K.Domain.Value]]]]
    var target_type: String
    var smooth: Optional[Float64]
    var cv: TargetEncoderCV
    var shuffle: Optional[Bool]
    var random_state: Optional[Int]
    var encodings_: List[NDArray[DType.float64]]
    var categories_: List[List[Optional[Self.K.Domain.Value]]]
    var target_type_: String
    var target_mean_: NDArray[DType.float64]
    var classes_: Optional[Self.L]
    var n_features_in_: Int
    var feature_names_in_: Optional[List[String]]
    var fit_warnings: List[FitWarning]
    var _core: _EncoderCore[Self.K]

    def __init__(out self, categories: Optional[List[List[Optional[Self.K.Domain.Value]]]] = None,
        target_type: String = "auto", smooth: Optional[Float64] = None, cv: TargetEncoderCV = 5,
        shuffle: Optional[Bool] = None, random_state: Optional[Int] = None,
    ) raises:
        _check_kind_container[Self.Y, Self.L]()
        self._table_output = False
        self.categories = categories.copy()
        self.target_type = target_type
        self.smooth = smooth
        self.cv = cv.copy()
        self.shuffle = shuffle
        self.random_state = random_state
        self.encodings_ = List[NDArray[DType.float64]]()
        self.categories_ = List[List[Optional[Self.K.Domain.Value]]]()
        self.target_type_ = ""
        self.target_mean_ = vector[DType.float64](0)
        self.classes_ = None
        self.n_features_in_ = 0
        self.feature_names_in_ = None
        self.fit_warnings = []
        self._core = _EncoderCore[Self.K]()

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return Self.Params(self.categories.copy(), self.target_type, self.smooth, self.cv.copy(), self.shuffle, self.random_state)

    def set_params[
        origin: MutOrigin,
        params_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.categories = params.categories.copy()
        self.target_type = params.target_type
        self.smooth = params.smooth
        self.cv = params.cv.copy()
        self.shuffle = params.shuffle
        self.random_state = params.random_state
        return self

    def set_params[
        origin: MutOrigin,
    ](
        ref[origin] self,
        *,
        target_type: Optional[String] = None,
        smooth: Optional[Optional[Float64]] = None,
        cv: _CVUpdate = NoneType(),
        shuffle: Optional[Optional[Bool]] = None,
        random_state: Optional[Optional[Int]] = None,
    ) raises -> ref[self] Self:
        """Omit cv to keep it or pass None to select automatic five-fold CV.

        For nested optionals, an outer None keeps the current configuration.
        """
        if target_type:
            self.target_type = target_type.value()
        if smooth:
            self.smooth = smooth.value()
        if cv.isa[Int]():
            self.cv = TargetEncoderCV(cv[Int])
        elif cv.isa[KFold]():
            self.cv = TargetEncoderCV(cv[KFold].copy())
        elif cv.isa[StratifiedKFold]():
            self.cv = TargetEncoderCV(cv[StratifiedKFold].copy())
        elif cv.isa[TargetEncoderSplits]():
            self.cv = TargetEncoderCV(cv[TargetEncoderSplits].copy())
        elif cv.isa[type_of(None)]():
            self.cv = TargetEncoderCV(None)
        elif cv.isa[GroupKFold]():
            self.cv = TargetEncoderCV(cv[GroupKFold].copy())
        elif cv.isa[StratifiedGroupKFold]():
            self.cv = TargetEncoderCV(cv[StratifiedGroupKFold].copy())
        elif cv.isa[LeaveOneOut]():
            self.cv = TargetEncoderCV(cv[LeaveOneOut].copy())
        elif cv.isa[LeaveOneGroupOut]():
            self.cv = TargetEncoderCV(cv[LeaveOneGroupOut].copy())
        elif cv.isa[PredefinedSplit]():
            self.cv = TargetEncoderCV(cv[PredefinedSplit].copy())
        elif cv.isa[RepeatedKFold]():
            self.cv = TargetEncoderCV(cv[RepeatedKFold].copy())
        elif cv.isa[RepeatedStratifiedKFold]():
            self.cv = TargetEncoderCV(cv[RepeatedStratifiedKFold].copy())
        elif cv.isa[LeavePOut]():
            self.cv = TargetEncoderCV(cv[LeavePOut].copy())
        elif cv.isa[LeavePGroupsOut]():
            self.cv = TargetEncoderCV(cv[LeavePGroupsOut].copy())
        elif cv.isa[ShuffleSplit]():
            self.cv = TargetEncoderCV(cv[ShuffleSplit].copy())
        elif cv.isa[GroupShuffleSplit]():
            self.cv = TargetEncoderCV(cv[GroupShuffleSplit].copy())
        elif cv.isa[StratifiedShuffleSplit]():
            self.cv = TargetEncoderCV(cv[StratifiedShuffleSplit].copy())
        elif cv.isa[TimeSeriesSplit]():
            self.cv = TargetEncoderCV(cv[TimeSeriesSplit].copy())
        if shuffle:
            self.shuffle = shuffle.value()
        if random_state:
            self.random_state = random_state.value()
        return self

    def __sklearn_clone__(self) raises -> Self:
        var result = Self()
        _ = result.set_params(self.get_params())
        result._table_output = self._table_output
        return result^

    def __sklearn_is_fitted__(self) -> Bool:
        return self._core.fitted

    def get_target_mean(self) raises -> Self.TargetMean:
        """Return a scalar for binary or continuous targets, or owned class means."""
        check_fitted(self._core.fitted, "TargetEncoder")
        if self.target_type_ == "multiclass":
            return Self.TargetMean(self.target_mean_.copy())
        return Self.TargetMean(self.target_mean_.unsafe_get(0))

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        self._table_output = _table_output_mode(transform, self._table_output, "TargetEncoder")
        return self

    # -- fitting ------------------------------------------------------------

    def _validate_params(self) raises:
        var t = self.target_type
        if t != "auto" and t != "continuous" and t != "binary" and t != "multiclass":
            raise Error("ValueError: The 'target_type' parameter of TargetEncoder must be a str among {'auto', 'binary', 'continuous', 'multiclass'}. Got '" + t + "' instead.")
        if self.smooth and (isnan(self.smooth.value()) or self.smooth.value() < 0):
            raise Error("ValueError: The 'smooth' parameter of TargetEncoder must be a str among {'auto'} or a float in the range [0.0, inf). Got " + String(self.smooth.value()) + " instead.")
        if self.cv.isa[Int]() and self.cv[Int] < 2:
            raise Error("ValueError: The 'cv' parameter of TargetEncoder must be an int in the range [2, inf), a supported splitter, TargetEncoderSplits, or None. Got " + String(self.cv[Int]) + " instead.")
        if self.random_state and (self.random_state.value() < 0 or self.random_state.value() > 4294967295):
            raise Error("ValueError: The 'random_state' parameter of TargetEncoder must be an int in the range [0, 4294967295], an instance of 'numpy.random.mtrand.RandomState' or None or a str among {'deprecated'}. Got " + String(self.random_state.value()) + " instead.")

    def _target(mut self, y: Self.Y.Labels, n: Int) raises -> _Target:
        """Infer target_type_, set classes_, build the numeric target (_fit_encodings_all)."""
        var kind = self.target_type
        if kind == "auto":
            kind = Self.Y.target_type(y)
            if kind != "binary" and kind != "multiclass" and kind != "continuous":
                raise Error("ValueError: Unknown label type: Target type was inferred to be '" + kind + "'. Only ('binary', 'multiclass', 'continuous') are supported.")
        if kind == "continuous":
            _ = Self.Y.column_length(y)
            var values = List[Float64](capacity=n)
            for i in range(n):
                var value = Self.Y.get(y, i)
                if Self.Y.is_nan(value):
                    raise Error("ValueError: Input y contains NaN.")
                var number = Self.Y.number(value)
                if number - number != 0:
                    raise Error("ValueError: Input y contains infinity or a value too large for dtype('" + String(Self.Y.number_dtype) + "').")
                values.append(number)
            self.target_type_ = kind
            self.classes_ = None
            return _Target(values^, List[Int](), 1, False, False)
        if kind == "multiclass":
            # LabelBinarizer's target checks; its columns are one-vs-all codes.
            var binarizer = LabelBinarizer[Self.Y]()
            _ = binarizer.fit(y)
            if binarizer.y_type_ == "multilabel-indicator":
                _ = Self.Y.column_length(y)  # raises: TargetEncoder targets are 1d
            if Self.Y.rows(binarizer.classes_) == 2:
                raise Error("ValueError: target_type='multiclass' cannot encode a target with exactly 2 classes (sklearn raises IndexError); use target_type='binary'")
        var encoder = LabelEncoder[Self.Y]()
        var encoded = encoder.fit_transform(y)
        var codes = List[Int](capacity=n)
        for i in range(n):
            codes.append(Int(encoded.unsafe_get(i)))
        var n_classes = Self.Y.rows(encoder.classes_)
        self.target_type_ = kind
        self.classes_ = rebind_var[Self.L](encoder.classes_.copy())
        if kind == "binary":
            var values = List[Float64](capacity=n)
            for code in codes:
                values.append(Float64(code))
            return _Target(values^, List[Int](), 1, False, False)
        return _Target(List[Float64](), codes^, n_classes, True, n_classes == 1)

    def _moments(self, target: _Target, column: Int, rows: List[Int], all_rows: Bool, n: Int) raises -> Tuple[Float64, Float64]:
        var need_var = not self.smooth
        if self.target_type_ == "continuous":
            return _mean_var[Self.Y.number_dtype](target, column, rows, all_rows, n, need_var)
        return _mean_var[DType.float64](target, column, rows, all_rows, n, need_var)

    def _fit(mut self, X: Self.Input, y: Self.Y.Labels) raises -> _Target:
        """sklearn `_fit_encodings_all`: categories, target, encodings on all rows."""
        self._validate_params()
        var n_y = Self.Y.rows(y)
        if len(X) and X[0].rows() != n_y:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(X[0].rows()) + ", " + String(n_y) + "]")
        var core = _EncoderCore[Self.K]()
        _ = core.fit(X, self.categories, "ignore", None, None, False)
        var n = X[0].rows()
        var target = self._target(y, n)
        var width = target.n_columns
        var none = List[Int]()
        var means = vector[DType.float64](width)
        var variances = List[Float64]()
        for c in range(width):
            var stats = self._moments(target, c, none, True, n)
            means.unsafe_set(c, stats[0])
            variances.append(stats[1])
        var encodings = List[NDArray[DType.float64]]()
        for i in range(core.n_features()):
            var codes = core.encode(i, X[i], "ignore")
            for c in range(width):
                encodings.append(_fit_encoding(codes, core.vocabularies[i].size(), target, c, none, True, self.smooth, means.unsafe_get(c), variances[c]))
        self.categories_ = core.categories()
        self.n_features_in_ = core.n_features()
        self.feature_names_in_ = None
        self.encodings_ = encodings^
        self.target_mean_ = means^
        self._core = core^
        return target^

    def _stratify_labels(self, y: Self.Y.Labels, n: Int) raises -> Optional[List[Int]]:
        """sklearn check_cv: StratifiedKFold labels when the target is classified and
        type_of_target(y) is binary/multiclass, else None (KFold)."""
        if self.target_type_ == "continuous":
            return None
        var kind = Self.Y.target_type(y)
        if kind != "binary" and kind != "multiclass":
            return None
        # Any equality coding of y works: classes are ranked by first appearance.
        var encoder = LabelEncoder[Self.Y]()
        var encoded = encoder.fit_transform(y)
        var labels = List[Int](capacity=n)
        for i in range(n):
            labels.append(Int(encoded.unsafe_get(i)))
        return labels^

    def _n_splits(self) raises -> Int:
        if self.cv.isa[KFold]():
            return self.cv[KFold].n_splits
        if self.cv.isa[StratifiedKFold]():
            return self.cv[StratifiedKFold].n_splits
        if self.cv.isa[GroupKFold]():
            return self.cv[GroupKFold].n_splits
        if self.cv.isa[StratifiedGroupKFold]():
            return self.cv[StratifiedGroupKFold].n_splits
        if self.cv.isa[PredefinedSplit]():
            return self.cv[PredefinedSplit].get_n_splits()
        if self.cv.isa[RepeatedKFold]():
            return self.cv[RepeatedKFold].n_splits
        if self.cv.isa[RepeatedStratifiedKFold]():
            return self.cv[RepeatedStratifiedKFold].n_splits
        if self.cv.isa[TargetEncoderSplits]():
            return len(self.cv[TargetEncoderSplits])
        if self.cv.isa[Int]():
            return self.cv[Int]
        return 5

    def _shuffle(self) -> Bool:
        return self.shuffle.value() if self.shuffle else True

    def _training_rows(
        self, folds: List[Int], fold: Int, mut train: List[Int],
        splits: Optional[TargetEncoderSplits],
    ):
        train.clear()
        if splits:
            for row in splits.value()._pairs[fold].train:
                train.append(row)
            return
        if self.cv.isa[TargetEncoderSplits]():
            for row in self.cv[TargetEncoderSplits]._pairs[fold].train:
                train.append(row)
            return
        for row in range(len(folds)):
            if folds[row] != fold:
                train.append(row)

    def _cross_fit(
        self, X: Self.Input, target: _Target, folds: List[Int],
        splits: Optional[TargetEncoderSplits] = None,
    ) raises -> NDArray[DType.float64]:
        """sklearn fit_transform after check_cv: encodings fitted on each fold's training rows."""
        var n = X[0].rows()
        var width = target.n_columns
        var p = self._core.n_features()
        # Training mean and variance per fold and target column.
        var fold_means = List[List[Float64]]()
        var fold_variances = List[List[Float64]]()
        var train = List[Int](capacity=n)
        var n_splits = self._n_splits()
        if splits:
            n_splits = len(splits.value())
        elif self.cv.isa[LeaveOneOut]() or self.cv.isa[LeavePOut]():
            n_splits = n
        elif self.cv.isa[LeaveOneGroupOut]() or self.cv.isa[LeavePGroupsOut]():
            # Each group contributes one nonempty fold.
            n_splits = 0
            for fold in folds:
                n_splits = max(n_splits, fold + 1)
        for f in range(n_splits):
            self._training_rows(folds, f, train, splits)
            var mean_row = List[Float64]()
            var variance_row = List[Float64]()
            for c in range(width):
                var stats = self._moments(target, c, train, False, n)
                mean_row.append(stats[0])
                variance_row.append(stats[1])
            fold_means.append(mean_row^)
            fold_variances.append(variance_row^)
        var out_width = p * width
        var out = matrix[DType.float64](n, out_width)
        for i in range(p):
            var codes = self._core.encode(i, X[i], "ignore")
            var n_categories = self._core.vocabularies[i].size()
            for f in range(n_splits):
                self._training_rows(folds, f, train, splits)
                for c in range(width):
                    var encoding = _fit_encoding(codes, n_categories, target, c, train, False, self.smooth, fold_means[f][c], fold_variances[f][c])
                    var column = i * width + c
                    for r in range(n):
                        if folds[r] == f:
                            var code = Int(codes.unsafe_get(r))
                            if code >= 0:
                                out.unsafe_set(r * out_width + column, encoding.unsafe_get(code))
            # sklearn overwrites every unknown row once per fold, so the last
            # fold's training mean remains.
            for r in range(n):
                if Int(codes.unsafe_get(r)) < 0:
                    for c in range(width):
                        out.unsafe_set(r * out_width + i * width + c, fold_means[n_splits - 1][c])
        return out^

    def _class_codes(self, y: Self.Y.Labels) raises -> IndexArray:
        var kind = Self.Y.target_type(y)
        if kind != "binary" and kind != "multiclass":
            raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got '" + kind + "' instead.")
        var encoder = LabelEncoder[Self.Y]()
        return encoder.fit_transform(y)

    def _shuffle_label_codes(self, y: Self.Y.Labels) raises -> IndexArray:
        comptime if Self.Y.Labels == NDArray[DType.float32]:
            return SplitLabels(rebind[NDArray[DType.float32]](y)).stratify_codes()
        elif Self.Y.Labels == NDArray[DType.float64]:
            return SplitLabels(rebind[NDArray[DType.float64]](y)).stratify_codes()
        elif Self.Y.Labels == NDArray[DType.int64]:
            return SplitLabels(rebind[NDArray[DType.int64]](y)).stratify_codes()
        # String and custom label kinds supply a single column of values.
        var encoder = LabelEncoder[Self.Y]()
        return encoder.fit_transform(y)

    def _draw_shuffle_splits(
        self, n: Int, mut rng: RandomState,
        labels: Optional[IndexArray], groups: Optional[IndexArray],
    ) raises -> TargetEncoderSplits:
        if self.cv.isa[ShuffleSplit]():
            return TargetEncoderSplits(self.cv[ShuffleSplit].split(n, rng))
        if self.cv.isa[GroupShuffleSplit]():
            return TargetEncoderSplits(self.cv[GroupShuffleSplit].split(n, rng, groups=groups))
        return TargetEncoderSplits(self.cv[StratifiedShuffleSplit].split(n, rng, labels))

    def _shuffle_cross_fit(
        self, X: Self.Input, y: Self.Y.Labels, target: _Target,
        groups: Optional[IndexArray],
    ) raises -> NDArray[DType.float64]:
        var seed: Optional[Int]
        var labels = Optional[IndexArray](None)
        if self.cv.isa[GroupShuffleSplit]():
            if not groups:
                raise Error("ValueError: groups are required for grouped TargetEncoder cross-fitting")
            seed = self.cv[GroupShuffleSplit].random_state
        else:
            if groups:
                raise Error("ValueError: this TargetEncoder cv does not accept groups")
            if self.cv.isa[ShuffleSplit]():
                seed = self.cv[ShuffleSplit].random_state
            else:
                seed = self.cv[StratifiedShuffleSplit].random_state
                labels = self._shuffle_label_codes(y)
        var n = X[0].rows()
        var splits: TargetEncoderSplits
        var folds: List[Int]
        with check_random_state(seed) as rng:
            if not seed:
                _ = self._draw_shuffle_splits(n, rng[], labels, groups)._test_folds(n)
            splits = self._draw_shuffle_splits(n, rng[], labels, groups)
            folds = splits._test_folds(n)
        return self._cross_fit(X, target, folds, splits^)

    def _uses_grouped_folds(self) -> Bool:
        return (
            self.cv.isa[GroupKFold]()
            or self.cv.isa[StratifiedGroupKFold]()
            or self.cv.isa[LeaveOneGroupOut]()
            or self.cv.isa[LeavePGroupsOut]()
        )

    def _folds(
        self, y: Self.Y.Labels, n: Int, var groups: Optional[IndexArray],
        mut warnings: List[FitWarning],
    ) raises -> List[Int]:
        if self._uses_grouped_folds():
            if not groups:
                raise Error("ValueError: groups are required for grouped TargetEncoder cross-fitting")
            if self.cv.isa[LeaveOneGroupOut]():
                return _test_fold_assignments(self.cv[LeaveOneGroupOut].split(n, groups=groups), n)
            if self.cv.isa[LeavePGroupsOut]():
                ref splitter = self.cv[LeavePGroupsOut]
                var cursor = splitter.split(n, groups=groups)
                if splitter.n_groups != 1:
                    raise Error(_COVERAGE_ERROR)
                return _test_fold_assignments(cursor^, n)
            if self.cv.isa[GroupKFold]():
                ref splitter = self.cv[GroupKFold]
                var seed = splitter.random_state if splitter.shuffle else Optional[Int](0)
                with check_random_state(seed) as rng:
                    return _test_fold_assignments(splitter.split(n, groups.value(), rng[]), n)
            ref splitter = self.cv[StratifiedGroupKFold]
            var codes = self._class_codes(y)
            var smallest_class = _smallest_encoded_class(codes)
            var seed = splitter.random_state if splitter.shuffle else Optional[Int](0)
            with check_random_state(seed) as rng:
                var folds = _test_fold_assignments(splitter.split(n, rng[], codes^, groups^), n)
                _append_small_class_warning(warnings, smallest_class, splitter.n_splits)
                return folds^
        if groups:
            raise Error("ValueError: groups require GroupKFold, StratifiedGroupKFold, LeaveOneGroupOut, LeavePGroupsOut, or GroupShuffleSplit for TargetEncoder")
        if self.cv.isa[TimeSeriesSplit]():
            _ = self.cv[TimeSeriesSplit].split(n)
            raise Error(_COVERAGE_ERROR)
        if self.cv.isa[LeaveOneOut]():
            return _test_fold_assignments(self.cv[LeaveOneOut].split(n), n)
        if self.cv.isa[LeavePOut]():
            ref splitter = self.cv[LeavePOut]
            var cursor = splitter.split(n)
            if splitter.p != 1:
                raise Error(_COVERAGE_ERROR)
            return _test_fold_assignments(cursor^, n)
        if self.cv.isa[PredefinedSplit]():
            ref splitter = self.cv[PredefinedSplit]
            if splitter.test_fold.size != n:
                raise Error("ValueError: PredefinedSplit must supply one test_fold entry per input row")
            var folds = _test_fold_assignments(splitter.split(), n)
            for fold in folds:
                if fold == -1:
                    raise Error(_COVERAGE_ERROR)
            return folds^
        if self.cv.isa[TargetEncoderSplits]():
            return self.cv[TargetEncoderSplits]._test_folds(n)
        # One repeat is a shuffled fold partition. For an unseeded splitter,
        # sklearn's coverage pass advances the global RNG before cross-fitting.
        if self.cv.isa[RepeatedKFold]():
            ref repeated = self.cv[RepeatedKFold]
            if repeated.n_repeats != 1:
                raise Error(_COVERAGE_ERROR)
            var splitter = KFold(repeated.n_splits, shuffle=True)
            with check_random_state(repeated.random_state) as rng:
                if not repeated.random_state:
                    _ = splitter.split(n, rng[])
                return _test_fold_assignments(splitter.split(n, rng[]), n)
        if self.cv.isa[RepeatedStratifiedKFold]():
            ref repeated = self.cv[RepeatedStratifiedKFold]
            if repeated.n_repeats != 1:
                raise Error(_COVERAGE_ERROR)
            var splitter = StratifiedKFold(repeated.n_splits, shuffle=True)
            var codes = self._class_codes(y)
            with check_random_state(repeated.random_state) as rng:
                if not repeated.random_state:
                    _ = splitter.split(n, codes, rng[])
                var folds = _test_fold_assignments(splitter.split(n, codes, rng[]), n)
                # sklearn checks validation coverage, then splits again for encoding.
                var smallest_class = _smallest_encoded_class(codes)
                _append_small_class_warning(warnings, smallest_class, splitter.n_splits)
                _append_small_class_warning(warnings, smallest_class, splitter.n_splits)
                return folds^
        if self.cv.isa[KFold]():
            ref splitter = self.cv[KFold]
            var seed = splitter.random_state if splitter.shuffle else Optional[Int](0)
            with check_random_state(seed) as rng:
                return _test_fold_assignments(splitter.split(n, rng[]), n)
        if self.cv.isa[StratifiedKFold]():
            ref splitter = self.cv[StratifiedKFold]
            var codes = self._class_codes(y)
            var seed = splitter.random_state if splitter.shuffle else Optional[Int](0)
            with check_random_state(seed) as rng:
                var folds = _test_fold_assignments(splitter.split(n, codes, rng[]), n)
                _append_small_class_warning(warnings, _smallest_encoded_class(codes), splitter.n_splits)
                return folds^
        var labels = self._stratify_labels(y, n)
        if labels:
            return _stratified_folds(labels.value(), self._n_splits(), self._shuffle(), self.random_state, warnings)
        return kfold_test_folds(n, self._n_splits(), self._shuffle(), self.random_state)

    def _folds(
        self, y: Self.Y.Labels, n: Int, mut random_state: RandomState,
        mut warnings: List[FitWarning],
    ) raises -> List[Int]:
        var labels = self._stratify_labels(y, n)
        if labels:
            return _stratified_folds(labels.value(), self._n_splits(), self._shuffle(), random_state, warnings)
        return kfold_test_folds(n, self._n_splits(), self._shuffle(), random_state)

    def fit[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        ref[y_origin] y: Self.L,
    ) raises -> ref[self] Self:
        """Learn encodings on all of X (fit then transform is not cross-fitted)."""
        _ = self._fit(X, rebind[Self.Y.Labels](y))
        self.fit_warnings.clear()
        return self

    def fit_named[
        origin: MutOrigin,
        x_origin: ImmOrigin,
        y_origin: ImmOrigin,
    ](
        ref[origin] self,
        ref[x_origin] X: Self.Input,
        feature_names: List[String],
        ref[y_origin] y: Self.L,
    ) raises -> ref[self] Self:
        check_names_length(feature_names, len(X))
        _ = self.fit(X, y)
        self.feature_names_in_ = feature_names.copy()
        return self

    def fit[origin: MutOrigin, input_dtype: DType](
        ref[origin] self, X: ColumnTable[input_dtype], y: Self.L,
    ) raises -> ref[self] Self:
        var schema = X.schema()
        var columns = _table_columns[Self.K.Domain](X, len(schema.names))
        _ = self.fit_named(columns, schema.names, y)
        return self

    def fit_transform(mut self, X: Self.Input, y: Optional[Self.Target] = None) raises -> Self.Transformed:
        """Support FitTransformer composition while requiring a target."""
        if not y:
            raise Error("ValueError: TargetEncoder requires y")
        return self.fit_transform(X, y.value())

    def get_fit_transform_groups_request(self) -> GroupsRequest:
        """Request row groups when the configured CV splitter consumes them."""
        return GroupsRequest(self._uses_grouped_folds() or self.cv.isa[GroupShuffleSplit]())

    def fit_transform(
        mut self, X: Self.Input, y: Optional[Self.Target], *, groups: SplitLabels,
    ) raises -> Self.Transformed:
        """Cross-fit with a target and groups supplied by a typed parent."""
        if not y:
            raise Error("ValueError: TargetEncoder requires y")
        return self.fit_transform(X, y.value(), groups=groups)

    def _cross_fit_warnings(self, caller_owned_rng: Bool = False) -> List[FitWarning]:
        var warnings = List[FitWarning]()
        if self.shuffle or self.random_state or caller_owned_rng:
            warnings.append(FitWarning(
                "FutureWarning",
                "`TargetEncoder.shuffle` and `TargetEncoder.random_state` are "
                "deprecated in version 1.9 and will be removed in version 1.11. Pass a "
                "cross-validation generator as `cv` argument to specify the shuffling "
                "behaviour instead.",
            ))
        return warnings^

    def _fit_transform(
        mut self, X: Self.Input, y: Self.L, *,
        var groups: Optional[IndexArray] = None,
        var names: Optional[List[String]] = None,
    ) raises -> Self.Transformed:
        if names:
            check_names_length(names.value(), len(X))
        ref labels = rebind[Self.Y.Labels](y)
        var target = self._fit(X, labels)
        self.feature_names_in_ = names^
        var warnings = self._cross_fit_warnings()
        var encoded: Self.Transformed
        if (
            self.cv.isa[ShuffleSplit]() or self.cv.isa[GroupShuffleSplit]()
            or self.cv.isa[StratifiedShuffleSplit]()
        ):
            encoded = self._shuffle_cross_fit(X, labels, target, groups)
        else:
            var folds = self._folds(labels, X[0].rows(), groups^, warnings)
            encoded = self._cross_fit(X, target, folds)
        self.fit_warnings = warnings^
        return encoded^

    def fit_transform(mut self, X: Self.Input, y: Self.L) raises -> Self.Transformed:
        """Fit on all rows, then return the cross-fitted encoding of X.

        With integer or None `cv`, folds shuffle with `random_state` (an integer
        reseeds a fresh RandomState; None draws from the process default stream).
        Explicit split pairs are reused in the supplied order.
        """
        return self._fit_transform(X, y)

    def fit_transform(
        mut self, X: Self.Input, y: Self.L, *, groups: SplitLabels
    ) raises -> Self.Transformed:
        """Cross-fit with the configured grouped splitter and row group labels."""
        return self._fit_transform(X, y, groups=groups.group_codes())

    def fit_transform(mut self, X: Self.Input, y: Self.L, mut random_state: RandomState) raises -> NDArray[DType.float64]:
        """fit_transform shuffling folds with a caller-owned RandomState, advanced in place.

        The configured `random_state` is ignored, like passing a RandomState
        instance as sklearn's `random_state`. Requires integer or None cv.
        """
        if not (self.cv.isa[Int]() or self.cv.isa[type_of(None)]()):
            raise Error("ValueError: caller-owned RandomState requires integer cv or None")
        ref labels = rebind[Self.Y.Labels](y)
        var target = self._fit(X, labels)
        var warnings = self._cross_fit_warnings(caller_owned_rng=True)
        var folds = self._folds(labels, X[0].rows(), random_state, warnings)
        var encoded = self._cross_fit(X, target, folds)
        self.fit_warnings = warnings^
        return encoded^

    def fit_transform_named(
        mut self, X: Self.Input, feature_names: List[String], y: Self.L
    ) raises -> NDArray[DType.float64]:
        return self._fit_transform(X, y, names=feature_names.copy())

    def fit_transform_named(
        mut self, X: Self.Input, feature_names: List[String], y: Self.L, *,
        groups: SplitLabels,
    ) raises -> NDArray[DType.float64]:
        return self._fit_transform(X, y, groups=groups.group_codes(), names=feature_names.copy())

    def fit_transform_table(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.LabeledOutput:
        var encoded = self.fit_transform(X, y)
        return Self.LabeledOutput(encoded, self.get_feature_names_out())

    def fit_transform_table(
        mut self, X: Self.Input, y: Self.L,
    ) raises -> Self.LabeledOutput:
        var encoded = self.fit_transform(X, y)
        return Self.LabeledOutput(encoded, self.get_feature_names_out())

    def fit_transform_table(
        mut self, X: Self.Input, y: Self.L, *, groups: SplitLabels,
    ) raises -> Self.LabeledOutput:
        var encoded = self.fit_transform(X, y, groups=groups)
        return Self.LabeledOutput(encoded, self.get_feature_names_out())

    def fit_transform[input_dtype: DType](
        mut self, X: ColumnTable[input_dtype], y: Self.L, *,
        groups: Optional[SplitLabels] = None,
    ) raises -> Self.Transformed:
        """Cross-fit named categorical columns and return the dense encoding."""
        var schema = X.schema()
        var columns = _table_columns[Self.K.Domain](X, len(schema.names))
        var group_codes: Optional[IndexArray] = None
        if groups:
            group_codes = groups.value().group_codes()
        return self._fit_transform(columns, y, groups=group_codes^, names=schema.names.copy())

    def fit_transform_table[input_dtype: DType](
        mut self, X: ColumnTable[input_dtype], y: Self.L, *,
        groups: Optional[SplitLabels] = None,
    ) raises -> Self.LabeledOutput:
        var encoded = self.fit_transform(X, y, groups=groups)
        return Self.LabeledOutput(encoded, self.get_feature_names_out())

    def fit_transform_output(
        mut self, X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X, y))

    def fit_transform_output(
        mut self, X: Self.Input, y: Self.L, *, groups: SplitLabels,
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X, y, groups=groups))

    def fit_transform_output[input_dtype: DType](
        mut self, X: ColumnTable[input_dtype], y: Self.L, *,
        groups: Optional[SplitLabels] = None,
    ) raises -> Self.TransformOutput:
        return self._selected_output(self.fit_transform(X, y, groups=groups))

    # -- transformation -------------------------------------------------------

    def transform(self, X: Self.Input) raises -> NDArray[DType.float64]:
        """Encode with `encodings_`; unknown categories get `target_mean_`."""
        check_fitted(self._core.fitted, "TargetEncoder")
        self._core.check_transform(X, "TargetEncoder")
        var n = X[0].rows()
        var width = self.target_mean_.size
        var out_width = len(X) * width
        var out = matrix[DType.float64](n, out_width)
        for i in range(len(X)):
            var codes = self._core.encode(i, X[i], "ignore")
            for c in range(width):
                ref encoding = self.encodings_[i * width + c]
                var mean = self.target_mean_.unsafe_get(c)
                for r in range(n):
                    var code = Int(codes.unsafe_get(r))
                    out.unsafe_set(r * out_width + i * width + c, encoding.unsafe_get(code) if code >= 0 else mean)
        return out^

    def transform[input_dtype: DType](
        self, X: ColumnTable[input_dtype],
    ) raises -> Self.Transformed:
        """Encode named categorical columns in fitted feature order."""
        return self.transform(self._transform_table_columns(X))

    def transform_table(self, X: Self.Input) raises -> Self.LabeledOutput:
        var encoded = self.transform(X)
        return Self.LabeledOutput(encoded, self.get_feature_names_out())

    def _transform_table_columns[input_dtype: DType](
        self, X: ColumnTable[input_dtype],
    ) raises -> Self.Input:
        check_fitted(self._core.fitted, "TargetEncoder")
        var schema = X.schema()
        if self.feature_names_in_ and schema.names != self.feature_names_in_.value():
            raise Error("ValueError: feature names must match feature_names_in_ in order")
        return _table_columns[Self.K.Domain](X, len(schema.names))

    def transform_table[input_dtype: DType](
        self, X: ColumnTable[input_dtype],
    ) raises -> Self.LabeledOutput:
        return self.transform_table(self._transform_table_columns(X))

    def _selected_output(self, var encoded: Self.Transformed) raises -> Self.TransformOutput:
        if self._table_output:
            return Self.TransformOutput(Self.LabeledOutput(encoded, self.get_feature_names_out()))
        return Self.TransformOutput(encoded^)

    def transform_output(self, X: Self.Input) raises -> Self.TransformOutput:
        return self._selected_output(self.transform(X))

    def transform_output[input_dtype: DType](
        self, X: ColumnTable[input_dtype],
    ) raises -> Self.TransformOutput:
        return self.transform_output(self._transform_table_columns(X))

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        """Input names; a multiclass target gives `<feature>_<class>` per class."""
        check_fitted(self._core.fitted, "TargetEncoder")
        var names = feature_names_in(self.n_features_in_, self.feature_names_in_, input_features)
        if self.target_type_ != "multiclass":
            return names^
        ref classes = rebind[Self.Y.Labels](self.classes_.value())
        var result = List[String]()
        for name in names:
            for c in range(Self.Y.rows(classes)):
                result.append(name + "_" + Self.Y.python_str(Self.Y.get(classes, c)))
        return result^
