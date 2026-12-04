"""Lifecycle contracts for TargetEncoder and its KFold/StratifiedKFold fold stand-ins."""
from numojo import NDArray, Shape, Item, zeros
from std.math import isnan, abs
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie.compose._table import ColumnTable
from moxie.metadata_routing import FitTransformGroupsRequestProvider
from moxie.model_selection import (
    GroupKFold, GroupShuffleSplit, IndexSplit, KFold, LeaveOneGroupOut, LeaveOneOut,
    LeavePGroupsOut, LeavePOut,
    PredefinedSplit,
    RepeatedKFold, RepeatedStratifiedKFold, SplitLabels, StratifiedGroupKFold,
    SplitSize, StratifiedKFold, StratifiedShuffleSplit, TimeSeriesSplit,
)
from moxie.utils._categorical import categorical_column, CategoricalColumn, StringCategories, NumericCategories
from moxie.utils._random import RandomState, seed_global_random_state
from moxie.preprocessing import TargetEncoder, TargetEncoderSplits, TargetPreprocessor
from moxie.preprocessing._label import StringLabels, NumericLabels
from moxie.preprocessing._vocabulary import StringKind, NumericKind
from moxie.preprocessing._target_encoder import kfold_test_folds, stratified_kfold_test_folds


def generic_fit[P: TargetPreprocessor](mut model: P, X: P.Input, y: P.Target) raises -> P.Transformed:
    # Compile-time trait conformance plus generic dispatch.
    _ = model.fit(X, y)
    return model.transform(X)


def fit_with_group_metadata[E: FitTransformGroupsRequestProvider](
    mut model: E, X: E.Input, y: Optional[E.Target],
    metadata: Dict[String, E.FitTransformGroups],
) raises -> E.Transformed:
    var groups = model.get_fit_transform_groups_request().route(metadata)
    if groups:
        return model.fit_transform(X, y, groups=groups.value())
    return model.fit_transform(X, y)


def table() raises -> List[CategoricalColumn[StringCategories]]:
    var color: List[Optional[String]] = []
    var size: List[Optional[String]] = []
    var colors: List[String] = ["red", "blue", "red", "green", "blue", "red", "blue", "red", "green", "red"]
    var sizes: List[String] = ["s", "m", "m", "l", "s", "s", "m", "l", "s", "m"]
    for i in range(10):
        color.append(Optional[String](colors[i]))
        size.append(None if i == 3 else Optional[String](sizes[i]))
    var result: List[CategoricalColumn[StringCategories]] = [categorical_column(color), categorical_column(size)]
    return result^


def floats(values: List[Float64]) raises -> NDArray[DType.float64]:
    var result = zeros[DType.float64](Shape(len(values)))
    for i in range(len(values)):
        result.unsafe_set(i, values[i])
    return result^


def ints(values: List[Int]) raises -> NDArray[DType.int64]:
    var result = zeros[DType.int64](Shape(len(values)))
    for i in range(len(values)):
        result.unsafe_set(i, Int64(values[i]))
    return result^


def target() raises -> NDArray[DType.float64]:
    return floats([1.0, 4.0, 2.0, 8.0, 5.0, 0.5, 3.0, 1.5, 9.0, 2.5])


def assert_same(a: NDArray[DType.float64], b: NDArray[DType.float64]) raises:
    assert_equal(a.size, b.size)
    for k in range(a.size):
        assert_equal(a.unsafe_get(k), b.unsafe_get(k))


def test_lifecycle() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(random_state=0)
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_feature_names_out()
    var Z = model.fit_transform(X, y)
    assert_equal(Z.shape[0], 10)
    assert_equal(Z.shape[1], 2)
    assert_equal(model.target_type_, "continuous")
    assert_false(Bool(model.classes_))
    assert_equal(model.n_features_in_, 2)
    assert_equal(len(model.encodings_), 2)
    assert_equal(model.encodings_[1].size, 4)  # l, m, s, None
    assert_false(Bool(model.categories_[1][3]))
    assert_equal(model.target_mean_.size, 1)
    assert_true(abs(model.target_mean_.item(0) - 3.65) < 1e-12)
    # Cross fitting differs from fit().transform() by design.
    var plain = model.transform(X)
    var differs = False
    for k in range(Z.size):
        differs = differs or Z.unsafe_get(k) != plain.unsafe_get(k)
    assert_true(differs)
    # A seeded fit_transform is deterministic; fit learns the same state.
    var again = TargetEncoder(random_state=0)
    assert_same(again.fit_transform(X, y), Z)
    var fitted = TargetEncoder(random_state=0)
    assert_same(generic_fit(fitted, X, y), plain)
    # Unknown categories encode as the target mean.
    var other: List[Optional[String]] = [Optional[String]("violet"), Optional[String]("red")]
    var sizes: List[Optional[String]] = [Optional[String]("m"), Optional[String]("xl")]
    var unseen: List[CategoricalColumn[StringCategories]] = [categorical_column(other), categorical_column(sizes)]
    var U = model.transform(unseen)
    assert_equal(U.item(0, 0), model.target_mean_.item(0))
    assert_equal(U.item(1, 1), model.target_mean_.item(0))
    assert_equal(U.item(1, 0), model.encodings_[0].item(2))  # red
    with assert_raises(contains="is expecting 2 features"):
        var narrow: List[CategoricalColumn[StringCategories]] = [X[0].copy()]
        _ = model.transform(narrow)
    # Names, clone and repeat fits.
    var names = model.get_feature_names_out()
    assert_equal(names[1], "x1")
    var named: List[String] = ["color", "size"]
    _ = model.fit_named(X, named, y)
    assert_equal(model.get_feature_names_out()[0], "color")
    _ = model.fit(X, y)
    assert_false(Bool(model.feature_names_in_))
    var copy = clone(model)
    assert_false(copy.__sklearn_is_fitted__())
    assert_equal(copy.random_state.value(), 0)
    _ = model.set_output(transform="default")
    with assert_raises(contains="output must be 'default' or 'table'"):
        _ = model.set_output(transform="pandas")


def fit_labeled[E: LabeledTransformer](
    mut encoder: E, X: E.Input, var y: Optional[E.Target],
) raises -> E.LabeledOutput where conforms_to(E.Target, Deinitable):
    return encoder.fit_transform_table(X, y^)


def test_labeled_output() raises:
    var X = table()
    var y = target()
    var named = ColumnTable(zeros[DType.float32](Shape(10, 0)), [])
    var colors = List[String](capacity=10)
    for row in range(10):
        colors.append(X[0].get(row).value())
    named.add_strings("color", colors)
    named.add_categorical("size", X[1])
    var swapped = ColumnTable(zeros[DType.float32](Shape(10, 0)), [])
    swapped.add_categorical("size", X[1])
    swapped.add_categorical("color", X[0])

    var model = TargetEncoder(random_state=0)
    with assert_raises(contains="NotFittedError"):
        _ = model.transform_table(named)
    with assert_raises(contains="requires y"):
        _ = fit_labeled(model, X, None)
    assert_false(model.__sklearn_is_fitted__())

    var positional = fit_labeled(model, X, y.copy())
    assert_equal(positional.schema().names[0], "x0")
    var training = model.fit_transform_table(named, y)
    assert_equal(training.schema().names[0], "color")
    assert_equal(training.schema().names[1], "size")
    assert_equal(training.schema().dtypes[0], "float64")
    assert_same(training.values(), positional.values())
    var inference = model.transform_table(named)
    assert_same(inference.values(), model.transform(X))
    assert_true(training.values().item(0, 0) != inference.values().item(0, 0))
    _ = model.fit(named, y)
    assert_same(model.transform_table(named).values(), inference.values())
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = model.transform_table(swapped)
    with assert_raises(contains="NotFittedError"):
        _ = clone(model).transform_table(X)

    var numeric = ColumnTable(zeros[DType.float32](Shape(10, 2)), ["color", "size"])
    with assert_raises(contains="requires string storage"):
        _ = model.transform_table(numeric)
    var refit = model.fit_transform_table(X, y)
    assert_equal(refit.schema().names[0], "x0")
    assert_equal(training.schema().names[0], "color")
    assert_same(training.values(), refit.values())


def fit_selected[E: ConfigurableTransformOutput](
    mut encoder: E, X: E.Input, var y: Optional[E.Target],
) raises -> E.TransformOutput where conforms_to(E.Target, Deinitable):
    return encoder.fit_transform_output(X, y^)


def test_runtime_output() raises:
    comptime ArrayOutput = NDArray[DType.float64]
    comptime TableOutput = ColumnTable[DType.float64]
    var X = table()
    var y = target()
    var named = ColumnTable(zeros[DType.float32](Shape(10, 0)), [])
    named.add_categorical("color", X[0])
    named.add_categorical("size", X[1])
    var swapped = ColumnTable(zeros[DType.float32](Shape(10, 0)), [])
    swapped.add_categorical("size", X[1])
    swapped.add_categorical("color", X[0])

    var model = TargetEncoder(random_state=0)
    with assert_raises(contains="requires y"):
        _ = fit_selected(model, X, None)
    assert_false(model.__sklearn_is_fitted__())
    var plain = model.fit_transform_output(named, y)
    assert_true(plain.isa[ArrayOutput]())
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = model.transform_output(swapped)
    with assert_raises(contains="ValueError: The feature names should match those that were passed during fit.\nFeature names must be in the same order as they were in fit."):
        _ = model.transform(swapped)
    var named_training = model.set_output(transform="table").fit_transform_output(named, y)
    assert_equal(named_training[TableOutput].schema().names[0], "color")
    assert_same(named_training[TableOutput].values(), plain[ArrayOutput])
    var inference = model.set_output().transform_output(named)
    assert_same(inference[TableOutput].values(), model.transform(X))

    var fresh = clone(model)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_output(named)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform(named)
    var positional = fit_selected(fresh, X, y.copy())
    assert_equal(positional[TableOutput].schema().names[0], "x0")
    assert_equal(positional[TableOutput].schema().dtypes[0], "float64")
    assert_same(positional[TableOutput].values(), plain[ArrayOutput])
    assert_true(fresh.set_output(transform="default").transform_output(X).isa[ArrayOutput]())
    assert_true(model.transform_output(named).isa[TableOutput]())


def test_params() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(smooth=2.0, cv=3, shuffle=False)
    var params = model.get_params()
    assert_equal(params.smooth.value(), 2.0)
    assert_equal(params.cv[Int], 3)
    assert_false(params.shuffle.value())
    _ = model.set_params(smooth=Optional[Float64](None), cv=4, random_state=Optional[Int](7), shuffle=Optional[Bool](True))
    assert_false(Bool(model.smooth))
    assert_equal(model.cv[Int], 4)
    assert_equal(model.random_state.value(), 7)
    var record = model.get_params()
    record.target_type = "binary"
    _ = model.set_params(record)
    assert_equal(model.target_type, "binary")
    # Invalid parameters raise at fit, as sklearn validates there.
    var bad = TargetEncoder(target_type="ordinal")
    with assert_raises(contains="'target_type' parameter"):
        _ = bad.fit(X, y)
    var negative = TargetEncoder(smooth=Optional[Float64](-1.0))
    with assert_raises(contains="'smooth' parameter"):
        _ = negative.fit(X, y)
    var one = TargetEncoder(cv=1)
    with assert_raises(contains="'cv' parameter"):
        _ = one.fit_transform(X, y)
    var seed = TargetEncoder(random_state=-3)
    with assert_raises(contains="'random_state' parameter"):
        _ = seed.fit(X, y)
    var fixed = TargetEncoder(shuffle=False, random_state=0)
    _ = fixed.fit(X, y)  # only the cross-fitting splitter rejects this pair
    with assert_raises(contains="no effect since shuffle is False"):
        _ = fixed.fit_transform(X, y)
    var many = TargetEncoder(cv=11, random_state=0)
    with assert_raises(contains="n_splits=11 greater than the number of samples"):
        _ = many.fit_transform(X, y)
    var short = floats([1.0, 2.0])
    var default = TargetEncoder()
    with assert_raises(contains="inconsistent numbers of samples: [10, 2]"):
        _ = default.fit(X, short)
    var with_nan = target()
    with_nan.unsafe_set(4, Float64("nan"))
    with assert_raises(contains="Input y contains NaN"):
        _ = default.fit(X, with_nan)


def test_targets() raises:
    var X = table()
    # Binary: LabelEncoder codes, stratified folds.
    var labels: List[String] = ["no", "yes", "no", "yes", "yes", "no", "no", "no", "yes", "no"]
    var binary = TargetEncoder[StringKind, StringLabels](cv=2, random_state=1)
    var B = binary.fit_transform(X, labels)
    assert_equal(B.shape[1], 2)
    assert_equal(binary.target_type_, "binary")
    assert_equal(binary.classes_.value()[1], "yes")
    assert_true(abs(binary.target_mean_.item(0) - 0.4) < 1e-15)
    # Multiclass: one output per feature and class, names <feature>_<class>.
    var classes = ints([2, 0, 1, 2, 0, 1, 2, 0, 1, 1])
    var multi = TargetEncoder[StringKind, NumericLabels[DType.int64]](cv=3, random_state=0)
    var M = multi.fit_transform(X, classes)
    assert_equal(M.shape[1], 6)
    assert_equal(len(multi.encodings_), 6)
    assert_equal(multi.target_mean_.size, 3)
    var names = multi.get_feature_names_out()
    assert_equal(names[0], "x0_0")
    assert_equal(names[5], "x1_2")
    var two = TargetEncoder[StringKind, NumericLabels[DType.int64]](target_type="multiclass")
    with assert_raises(contains="exactly 2 classes"):
        _ = two.fit(X, ints([0, 1, 0, 1, 0, 1, 0, 1, 0, 1]))
    # Float class labels format as Python floats.
    var float_classes = floats([2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0])
    var named = TargetEncoder[StringKind, NumericLabels[DType.float64]](target_type="multiclass")
    _ = named.fit(X, float_classes)
    assert_equal(named.get_feature_names_out()[1], "x0_1.0")
    # Float32 continuous targets average in Float32, like NumPy.
    var y32 = zeros[DType.float32](Shape(10))
    for i in range(10):
        y32.unsafe_set(i, Float32(i) * Float32(0.1))
    var f32 = TargetEncoder[StringKind, NumericLabels[DType.float32]](random_state=0)
    _ = f32.fit_transform(X, y32)
    var m32 = f32.target_mean_.item(0)
    assert_equal(Float64(Float32(m32)), m32)
    assert_true(abs(m32 - 0.45) < 1e-6)
    # String targets cannot be continuous.
    var strings = TargetEncoder[StringKind, StringLabels](target_type="continuous")
    with assert_raises(contains="TypeError"):
        _ = strings.fit(X, labels)
    # Numeric features and explicit categories (an unseen value is unknown).
    var values = zeros[DType.int64](Shape(10))
    for i in range(10):
        values.unsafe_set(i, Int64(i % 3))
    var numeric: List[CategoricalColumn[NumericCategories[DType.int64]]] = [categorical_column(values)]
    var cats: List[List[Optional[Int64]]] = [[Optional[Int64](0), Optional[Int64](1)]]
    var explicit = TargetEncoder[NumericKind[DType.int64]](categories=Optional[List[List[Optional[Int64]]]](cats^), random_state=2, cv=2)
    var E = explicit.fit_transform(numeric, target())
    assert_equal(explicit.encodings_[0].size, 2)
    # Unknown rows (value 2) all carry the last fold's training mean.
    assert_equal(E.item(2, 0), E.item(5, 0))


def test_target_mean_shape_and_ownership() raises:
    comptime MeanVector = NDArray[DType.float64]
    var X = table()
    var encoder = TargetEncoder(random_state=0)
    with assert_raises(contains="NotFittedError"):
        _ = encoder.get_target_mean()

    _ = encoder.fit(X, target())
    var continuous = encoder.get_target_mean()
    assert_true(continuous.isa[Float64]())
    assert_equal(continuous[Float64], encoder.target_mean_.item(0))

    _ = encoder.fit(X, floats([2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0]))
    var multiclass = encoder.get_target_mean()
    assert_true(multiclass.isa[MeanVector]())
    assert_same(multiclass[MeanVector], encoder.target_mean_)
    multiclass[MeanVector].unsafe_set(0, 0.0)
    assert_equal(encoder.target_mean_.item(0), 0.3)

    _ = encoder.set_params(target_type="binary")
    assert_true(encoder.get_target_mean().isa[MeanVector]())
    _ = encoder.fit(X, floats([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]))
    var binary = encoder.get_target_mean()
    assert_true(binary.isa[Float64]())
    assert_equal(binary[Float64], 0.4)
    var unfitted = clone(encoder)
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.get_target_mean()


def test_folds_and_rng() raises:
    var plain = kfold_test_folds(7, 3, False, None)
    var expected: List[Int] = [0, 0, 0, 1, 1, 2, 2]
    assert_true(plain == expected)
    var labels: List[Int] = [5, 5, 5, 9, 9, 9]
    var strat = stratified_kfold_test_folds(labels, 3, False, None)
    var by_class: List[Int] = [0, 1, 2, 0, 1, 2]
    assert_true(strat == by_class)
    with assert_raises(contains="number of members in each class"):
        _ = stratified_kfold_test_folds(labels, 4, False, None)
    # A borrowed RandomState advances: two draws differ, a fresh copy repeats.
    var rng = RandomState(3)
    var first = kfold_test_folds(20, 4, True, rng)
    var second = kfold_test_folds(20, 4, True, rng)
    assert_false(first == second)
    var fresh = RandomState(3)
    assert_true(kfold_test_folds(20, 4, True, fresh) == first)
    assert_true(kfold_test_folds(20, 4, True, Optional[Int](3)) == first)
    # None draws from the process stream, reproducible after reseeding.
    seed_global_random_state(5)
    var a = kfold_test_folds(20, 4, True, None)
    seed_global_random_state(5)
    assert_true(kfold_test_folds(20, 4, True, None) == a)
    # Estimator overload with a caller-owned state ignores random_state.
    var X = table()
    var y = target()
    var model = TargetEncoder(random_state=99)
    var state = RandomState(0)
    var Z = model.fit_transform(X, y, state)
    var seeded = TargetEncoder(random_state=0)
    assert_same(Z, seeded.fit_transform(X, y))


def test_cv_configuration() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(cv=KFold(3, shuffle=True, random_state=42))
    var integer = TargetEncoder(cv=3, shuffle=True, random_state=42)
    var expected = integer.fit_transform(X, y)
    assert_same(model.fit_transform(X, y), expected)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var config = fresh.get_params()
    assert_equal(config.cv[KFold].n_splits, 3)
    assert_equal(config.cv[KFold].random_state.value(), 42)
    var names: List[String] = ["color", "size"]
    assert_same(fresh.fit_transform_named(X, names, y), expected)
    assert_true(fresh.get_feature_names_out() == names)
    _ = model.set_params(cv=StratifiedKFold(3))
    with assert_raises(contains="Supported target types"):
        _ = model.fit_transform(X, y)
    with assert_raises(contains="caller-owned RandomState requires integer cv"):
        var state = RandomState(42)
        _ = model.fit_transform(X, y, state)
    _ = model.set_params(cv=KFold(11))
    with assert_raises(contains="n_splits exceeds sample count"):
        _ = model.fit_transform(X, y)
    _ = model.set_params(config)
    assert_same(model.fit_transform(X, y), expected)


def test_explicit_splits() raises:
    var X = table()
    var y = target()
    var first = ints([0, 1, 2, 3, 4])
    var second = ints([5, 6, 7, 8, 9])
    var pairs: List[IndexSplit] = [
        IndexSplit(second.copy(), first.copy()),
        IndexSplit(first.copy(), second.copy()),
    ]
    var explicit = TargetEncoderSplits(pairs)
    pairs[0].test.unsafe_set(0, 9)
    var cursor = TargetEncoderSplits(KFold(2).split(y.size))
    var model = TargetEncoder(cv=explicit^)
    var expected = model.fit_transform(X, y)
    var fitted = model.transform(X)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(len(fresh.get_params().cv[TargetEncoderSplits]), 2)
    assert_same(fresh.fit_transform(X, y), expected)
    assert_same(fresh.transform(X), fitted)
    _ = fresh.set_params(cv=cursor^)
    assert_same(fresh.fit_transform(X, y), expected)
    _ = fresh.set_params(model.get_params())
    assert_same(fresh.fit_transform(X, y), expected)

    with assert_raises(contains="must cover each sample index exactly once"):
        _ = fresh.set_params(cv=TargetEncoderSplits(pairs))
        _ = fresh.fit_transform(X, y)
    with assert_raises(contains="must cover each sample index exactly once"):
        _ = fresh.set_params(cv=TargetEncoderSplits(List[IndexSplit]()))
        _ = fresh.fit_transform(X, y)
    with assert_raises(contains="must cover each sample index exactly once"):
        var repeated: List[IndexSplit] = [IndexSplit(first.copy(), ints([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))]
        _ = fresh.set_params(cv=TargetEncoderSplits(repeated))
        _ = fresh.fit_transform(X, y)
    with assert_raises(contains="training index out of bounds"):
        var bad_train: List[IndexSplit] = [IndexSplit(ints([10]), first.copy())]
        _ = fresh.set_params(cv=TargetEncoderSplits(bad_train))
        _ = fresh.fit_transform(X, y)
    with assert_raises(contains="validation index out of bounds"):
        var bad_test: List[IndexSplit] = [IndexSplit(first.copy(), ints([-1]))]
        _ = fresh.set_params(cv=TargetEncoderSplits(bad_test))
        _ = fresh.fit_transform(X, y)
    with assert_raises(contains="split indices must be rank one"):
        var bad_rank: List[IndexSplit] = [
            IndexSplit(first.copy(), zeros[DType.int64](Shape(1, 1))),
        ]
        _ = TargetEncoderSplits(bad_rank)


def test_cv_none() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(cv=None, random_state=42)
    var default = TargetEncoder(random_state=42)
    assert_equal(default.cv[Int], 5)
    var expected = default.fit_transform(X, y)
    assert_same(model.fit_transform(X, y), expected)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.get_params().cv.isa[type_of(None)]())
    _ = fresh.set_params(cv=2)
    _ = fresh.set_params(target_type="continuous")
    assert_equal(fresh.cv[Int], 2)
    _ = fresh.set_params(cv=None)
    assert_true(fresh.cv.isa[type_of(None)]())
    assert_same(fresh.fit_transform(X, y), expected)
    _ = fresh.set_params(cv=KFold(2))
    _ = fresh.set_params(model.get_params())
    var state = RandomState(42)
    assert_same(fresh.fit_transform(X, y, state), expected)


def test_grouped_cv() raises:
    var X = table()
    var y = target()
    var groups = SplitLabels(ints([0, 1, 0, 2, 1, 3, 2, 4, 3, 4]))
    var splitter = GroupKFold(3, shuffle=True, random_state=42)
    var explicit = TargetEncoder(cv=TargetEncoderSplits(splitter.split(y.size, groups=groups)))
    var expected = explicit.fit_transform(X, y)
    var model = TargetEncoder(cv=splitter^)
    var metadata = Dict[String, SplitLabels]()
    metadata["groups"] = groups.copy()
    assert_equal(model.get_fit_transform_groups_request().requested_name().value(), "groups")
    assert_false(explicit.get_fit_transform_groups_request().requested_name())
    with assert_raises(contains="TargetEncoder requires y"):
        _ = fit_with_group_metadata(model, X, None, metadata)
    assert_false(model.__sklearn_is_fitted__())
    _ = model.fit(X, y)
    assert_same(model.transform(X), explicit.transform(X))
    with assert_raises(contains="groups are required"):
        _ = model.fit_transform(X, y)
    with assert_raises(contains="matching length"):
        _ = model.fit_transform(X, y, groups=SplitLabels(ints([0, 1])))
    with assert_raises(contains="exceeds group count"):
        _ = model.fit_transform(X, y, groups=SplitLabels(ints([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])))
    assert_same(model.fit_transform(X, y, groups=groups), expected)
    assert_same(fit_with_group_metadata(model, X, Optional(y.copy()), metadata), expected)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_fit_transform_groups_request().requested_name().value(), "groups")
    assert_equal(fresh.get_params().cv[GroupKFold].random_state.value(), 42)
    var names: List[String] = ["color", "size"]
    assert_same(fresh.fit_transform_named(X, names, y, groups=groups), expected)
    assert_true(fresh.get_feature_names_out() == names)
    _ = fresh.set_params(cv=StratifiedGroupKFold(2))
    with assert_raises(contains="Supported target types"):
        _ = fresh.fit_transform(X, y, groups=groups)
    assert_equal(fresh.get_params().cv[StratifiedGroupKFold].n_splits, 2)
    _ = fresh.set_params(cv=2)
    assert_false(fresh.get_fit_transform_groups_request().requested_name())
    assert_false(fresh.get_fit_transform_groups_request().route(metadata))
    with assert_raises(contains="groups require"):
        _ = fresh.fit_transform(X, y, groups=groups)
    _ = fresh.set_params(model.get_params())
    assert_equal(fresh.get_fit_transform_groups_request().requested_name().value(), "groups")
    assert_same(fresh.fit_transform(X, y, groups=groups), expected)


def test_leave_one_cv() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(cv=LeaveOneOut())
    var explicit = TargetEncoder(cv=TargetEncoderSplits(LeaveOneOut().split(y.size)))
    assert_same(model.fit_transform(X, y), explicit.fit_transform(X, y))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.get_params().cv.isa[LeaveOneOut]())
    assert_same(fresh.fit_transform(X, y), model.fit_transform(X, y))

    var groups = SplitLabels(["z", "a", "x", "a", "z", "x", "x", "z", "a", "z"])
    _ = explicit.set_params(cv=TargetEncoderSplits(LeaveOneGroupOut().split(y.size, groups=groups)))
    _ = fresh.set_params(cv=LeaveOneGroupOut())
    var expected = explicit.fit_transform(X, y)
    var names: List[String] = ["color", "size"]
    assert_same(fresh.fit_transform_named(X, names, y, groups=groups), expected)
    assert_true(fresh.get_feature_names_out() == names)
    _ = model.set_params(fresh.get_params())
    assert_true(model.cv.isa[LeaveOneGroupOut]())
    assert_same(model.fit_transform(X, y, groups=groups), expected)

    _ = fresh.set_params(cv=LeaveOneOut())
    with assert_raises(contains="groups require"):
        _ = fresh.fit_transform(X, y, groups=groups)


def test_leave_p_cv() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(cv=LeavePOut(1))
    var equivalent = TargetEncoder(cv=LeaveOneOut())
    var expected = equivalent.fit_transform(X, y)
    assert_same(model.fit_transform(X, y), expected)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_equal(fresh.get_params().cv[LeavePOut].p, 1)
    assert_same(fresh.fit_transform(X, y), expected)

    var groups = SplitLabels(["z", "a", "x", "a", "z", "x", "x", "z", "a", "z"])
    var names: List[String] = ["color", "size"]
    var grouped = TargetEncoder(cv=LeavePGroupsOut(1))
    _ = equivalent.set_params(cv=LeaveOneGroupOut())
    var expected_grouped = equivalent.fit_transform(X, y, groups=groups)
    assert_same(grouped.fit_transform_named(X, names, y, groups=groups), expected_grouped)
    assert_equal(grouped.get_feature_names_out(), names)
    _ = fresh.set_params(grouped.get_params())
    assert_equal(fresh.cv[LeavePGroupsOut].n_groups, 1)
    assert_same(fresh.fit_transform(X, y, groups=groups), expected_grouped)
    with assert_raises(contains="groups are required"):
        _ = fresh.fit_transform(X, y)

    for count in [0, 2]:
        _ = fresh.set_params(cv=LeavePGroupsOut(count))
        with assert_raises(contains="must cover each sample index exactly once"):
            _ = fresh.fit_transform(X, y, groups=groups)
        _ = fresh.set_params(cv=LeavePOut(count))
        with assert_raises(contains="must cover each sample index exactly once"):
            _ = fresh.fit_transform(X, y)
    _ = fresh.fit(X, y)
    assert_same(fresh.transform(X), model.transform(X))


def test_predefined_cv() raises:
    var X = table()
    var y = target()
    var splitter = PredefinedSplit(ints([8, -2, 8, 4, -2, 4, 8, 4, -2, 8]))
    var explicit = TargetEncoder(cv=TargetEncoderSplits(splitter.split()))
    var expected = explicit.fit_transform(X, y)
    var model = TargetEncoder(cv=splitter.copy())
    splitter.test_fold[Item(0)] = -1
    assert_same(model.fit_transform(X, y), expected)

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.get_params().cv.isa[PredefinedSplit]())
    _ = model.set_params(cv=splitter^)
    with assert_raises(contains="must cover each sample index exactly once"):
        _ = model.fit_transform(X, y)
    _ = model.fit(X, y)
    assert_same(model.transform(X), explicit.transform(X))

    _ = model.set_params(fresh.get_params())
    var names: List[String] = ["color", "size"]
    assert_same(model.fit_transform_named(X, names, y), expected)
    assert_true(model.get_feature_names_out() == names)


def test_repeated_cv() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(cv=RepeatedKFold(n_splits=3, n_repeats=1, random_state=0))
    var expected = TargetEncoder(cv=KFold(3, shuffle=True, random_state=0))
    var training = expected.fit_transform(X, y)
    assert_same(model.fit_transform(X, y), training)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.get_params().cv.isa[RepeatedKFold]())
    assert_same(fresh.fit_transform(X, y), training)

    _ = fresh.set_params(cv=RepeatedKFold(n_splits=3, n_repeats=2, random_state=0))
    with assert_raises(contains="must cover each sample index exactly once"):
        _ = fresh.fit_transform(X, y)
    _ = fresh.fit(X, y)
    assert_same(fresh.transform(X), expected.transform(X))

    _ = model.set_params(cv=RepeatedStratifiedKFold(n_splits=2, n_repeats=1, random_state=0))
    _ = fresh.set_params(model.get_params())
    assert_true(fresh.cv.isa[RepeatedStratifiedKFold]())
    _ = expected.set_params(cv=StratifiedKFold(2, shuffle=True, random_state=0))
    var labels = TargetEncoder[StringKind, NumericLabels[DType.int64]](cv=fresh.cv.copy())
    var stratified = TargetEncoder[StringKind, NumericLabels[DType.int64]](cv=expected.cv.copy())
    var classes = ints([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    var names: List[String] = ["color", "size"]
    assert_same(labels.fit_transform_named(X, names, classes), stratified.fit_transform(X, classes))
    var expected_names: List[String] = [
        "color_0", "color_1", "color_2", "size_0", "size_1", "size_2",
    ]
    assert_true(labels.get_feature_names_out() == expected_names)


def test_shuffle_cv() raises:
    var X = table()
    var y = target()
    var groups = SplitLabels(ints([0, 1, 0, 1, 0, 1, 0, 1, 0, 1]))
    var model = TargetEncoder()
    _ = model.set_params(cv=GroupShuffleSplit(2, test_size=SplitSize(1), random_state=0))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_true(fresh.get_params().cv.isa[GroupShuffleSplit]())

    var names: List[String] = ["color", "size"]
    var training = fresh.fit_transform_named(X, names, y, groups=groups)
    assert_same(model.fit_transform(X, y, groups=groups), training)
    assert_true(fresh.get_feature_names_out() == names)

    _ = fresh.set_params(cv=GroupShuffleSplit(2, test_size=SplitSize(1)))
    # Seed 5 covers every row on the first pass and repeats one group on the second.
    seed_global_random_state(5)
    with assert_raises(contains="must cover each sample index exactly once"):
        _ = fresh.fit_transform(X, y, groups=groups)

    var column_y32 = zeros[DType.float32](Shape(10, 1))
    for i in range(10):
        column_y32[Item(i, 0)] = Float32(i % 2)
    var model32 = TargetEncoder[StringKind, NumericLabels[DType.float32]](
        cv=StratifiedShuffleSplit(2, test_size=SplitSize(0.5), random_state=0)
    )
    with assert_raises(contains="rank-two Float32 stratification labels"):
        _ = model32.fit_transform(X, column_y32)

    _ = fresh.set_params(cv=TimeSeriesSplit(3, gap=1))
    assert_true(fresh.get_params().cv.isa[TimeSeriesSplit]())
    with assert_raises(contains="must cover each sample index exactly once"):
        _ = fresh.fit_transform(X, y)
    _ = fresh.fit(X, y)
    assert_same(fresh.transform(X), model.transform(X))


def test_fit_warning_lifecycle() raises:
    var X = table()
    var y = target()
    var model = TargetEncoder(shuffle=False)
    assert_equal(len(model.fit_warnings), 0)
    _ = model.fit_transform(X, y)
    assert_equal(len(model.fit_warnings), 1)
    assert_equal(model.fit_warnings[0].category, "FutureWarning")
    var fitted = model.copy()
    var fresh = clone(model)
    assert_equal(len(fresh.fit_warnings), 0)

    _ = model.set_params(cv=11)
    with assert_raises():
        _ = model.fit_transform(X, y)
    assert_equal(len(model.fit_warnings), 1)
    _ = model.transform(X)
    assert_equal(len(model.fit_warnings), 1)

    _ = model.set_params(cv=KFold(5), shuffle=Optional[Bool]())
    _ = model.fit_transform_named(X, ["color", "size"], y)
    assert_equal(len(model.fit_warnings), 0)
    assert_equal(len(fitted.fit_warnings), 1)
    _ = fitted.fit_named(X, ["color", "size"], y)
    assert_equal(len(fitted.fit_warnings), 0)

    var rng = RandomState(0)
    var caller_seeded = TargetEncoder()
    _ = caller_seeded.fit_transform(X, y, rng)
    assert_equal(len(caller_seeded.fit_warnings), 1)

    var imbalanced = zeros[DType.float64](Shape(10))
    imbalanced.unsafe_set(0, 1.0)
    _ = model.set_params(cv=3, shuffle=Optional[Bool](False))
    _ = model.fit_transform(X, imbalanced)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[0].category, "FutureWarning")
    assert_equal(model.fit_warnings[1].category, "UserWarning")
    var message = model.fit_warnings[1].message.copy()
    _ = model.set_params(cv=10)
    with assert_raises(contains="number of members in each class"):
        _ = model.fit_transform(X, imbalanced)
    assert_equal(len(model.fit_warnings), 2)
    assert_equal(model.fit_warnings[1].message, message)
    _ = model.fit(X, imbalanced)
    assert_equal(len(model.fit_warnings), 0)


def main() raises:
    test_lifecycle()
    test_labeled_output()
    test_runtime_output()
    test_params()
    test_targets()
    test_target_mean_shape_and_ownership()
    test_folds_and_rng()
    test_cv_configuration()
    test_explicit_splits()
    test_cv_none()
    test_grouped_cv()
    test_leave_one_cv()
    test_leave_p_cv()
    test_predefined_cv()
    test_repeated_cv()
    test_shuffle_cv()
    test_fit_warning_lifecycle()
    print("PASS target encoder lifecycle contracts")
