import numojo as nm
from std.math import abs, isnan
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie import clone
from moxie.utils._random import RandomState, check_random_state, seed_global_random_state
from moxie.compose import ColumnTable
from moxie.impute import IterativeBound, IterativeImputer
from moxie.impute._plumbing import MissingValue
from moxie.linear_model import BayesianRidge


def check_integer_input() raises:
    var X = nm.zeros[DType.int32](nm.Shape(4, 2))
    for i in range(4):
        X.unsafe_set(2 * i, Int32(i + 1))
        X.unsafe_set(2 * i + 1, Int32(2 * (i + 1)))
    X.unsafe_set(3, -1)
    var reversed = X.view_with_layout(nm.Shape(4, 2), nm.Strides(-2, 1), 6)
    var model = IterativeImputer(
        missing_values=MissingValue[DType.float64](-1), add_indicator=True, random_state=42,
    )
    with assert_raises():
        _ = model.transform(X)
    var filled: nm.NDArray[DType.float64] = model.fit(reversed).transform(X)
    assert_equal(filled.shape[1], 3)
    assert_true(abs(filled.unsafe_get(4) - 4) < 1e-5)
    assert_equal(filled.unsafe_get(5), 1)
    assert_equal(X.unsafe_get(3), Int32(-1))
    var names: List[String] = ["distance", "duration"]
    model.fit_named(reversed, names)
    var expected_names: List[String] = ["distance", "duration", "missingindicator_duration"]
    assert_equal(model.get_feature_names_out(), expected_names)
    with assert_raises():
        _ = model.fit(nm.zeros[DType.int32](nm.Shape(8)))
    with assert_raises():
        _ = model.fit(nm.zeros[DType.int32](nm.Shape(0, 2)))
    with assert_raises():
        _ = model.transform(nm.zeros[DType.int32](nm.Shape(4, 3)))
    assert_equal(model.get_feature_names_out(), expected_names)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var complete = nm.ones[DType.uint16](nm.Shape(4, 2))
    assert_equal(fresh.fit_transform(complete).shape[1], 2)
    var default_names: List[String] = ["x0", "x1"]
    assert_equal(fresh.get_feature_names_out(), default_names)


def check_boolean_input() raises:
    comptime Table = ColumnTable[DType.float64]
    var X = nm.ones[DType.bool](nm.Shape(3, 2))
    X.unsafe_set(1, False)
    var model = IterativeImputer(
        max_iter=0, missing_values=MissingValue[DType.float64](0), add_indicator=True,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(X)
    var names: List[String] = ["first", "second"]
    model.fit_named(X, names)
    var expected: List[String] = ["first", "second", "missingindicator_second"]
    var labeled = model.transform_table(X)
    assert_equal(labeled.schema().names, expected)
    var values: nm.NDArray[DType.float64] = model.transform(X)
    assert_equal(values.unsafe_get(1), 1.0)
    assert_equal(values.unsafe_get(2), 1.0)
    assert_false(Bool(X.unsafe_get(1)))
    with assert_raises(contains="rank-2"):
        _ = model.fit(nm.zeros[DType.bool](nm.Shape(3)))
    assert_equal(model.get_feature_names_out(), expected)
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var trained = fresh.set_output(transform="table").fit_transform_output(X)
    var generated: List[String] = ["x0", "x1", "missingindicator_x1"]
    assert_equal(trained[Table].schema().names, generated)
    var replayed = model.fit(X).set_output(transform="table").transform_output(X)
    assert_equal(replayed[Table].schema().names, generated)
    assert_equal(fresh.fit_transform_table(X).schema().names, generated)


def check_posterior() raises:
    var X = nm.zeros[DType.float64](nm.Shape(5, 2))
    for i in range(5):
        X.unsafe_set(2 * i, Float64(i))
        X.unsafe_set(2 * i + 1, Float64(i % 2))
    X.unsafe_set(3, Float64("nan"))
    var model = IterativeImputer(
        sample_posterior=True, random_state=42, max_iter=3, tol=1e6,
    )
    with assert_raises():
        _ = model.transform(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.get_random_state()
    var fitted = model.fit_transform(X)
    assert_equal(model.n_iter_, 3)
    assert_equal(len(model.imputation_sequence_), 6)
    var snapshot = model.get_random_state()
    var fitted_position = snapshot.state_position()
    _ = snapshot.next_uint32()
    assert_equal(model.get_random_state().state_position(), fitted_position)
    var first = model.transform(X)
    assert_true(fitted.unsafe_get(3) != first.unsafe_get(3))
    var copied = model.copy()
    var copied_position = copied.get_random_state().state_position()
    assert_true(copied_position != fitted_position)
    var second = model.transform(X)
    assert_true(model.get_random_state().state_position() != copied_position)
    assert_equal(copied.get_random_state().state_position(), copied_position)
    assert_true(first.unsafe_get(3) != second.unsafe_get(3))
    assert_equal(second.unsafe_get(3), copied.transform(X).unsafe_get(3))
    with assert_raises():
        _ = model.transform(nm.zeros[DType.float64](nm.Shape(4, 3)))
    assert_equal(model.transform(X).unsafe_get(3), copied.transform(X).unsafe_get(3))
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.get_random_state()
    assert_equal(fresh.fit_transform(X).unsafe_get(3), fitted.unsafe_get(3))
    assert_equal(fresh.transform(X).unsafe_get(3), first.unsafe_get(3))

    seed_global_random_state(42)
    var shared = IterativeImputer(max_iter=0)
    _ = shared.fit(X)
    var shared_fit_position = shared.get_random_state().state_position()
    var expected_word: UInt32
    with check_random_state() as generator:
        _ = generator[].next_uint32()
        var current = generator[].copy()
        expected_word = current.next_uint32()
    var shared_snapshot = shared.get_random_state()
    assert_true(shared_snapshot.state_position() != shared_fit_position)
    assert_equal(shared_snapshot.next_uint32(), expected_word)


def check_initial_random_snapshot() raises:
    var X = nm.ones[DType.float64](nm.Shape(2, 2))
    var source = RandomState(19)
    _ = source.standard_normal()
    var position = source.state_position()
    var expected = source.copy()
    var model = IterativeImputer(max_iter=0, random_state_snapshot=source.copy())
    assert_equal(source.state_position(), position)
    _ = source.next_uint32()
    _ = model.fit(X)
    var fitted = model.get_random_state()
    assert_equal(fitted.state_position(), position)
    assert_equal(fitted.standard_normal(), expected.standard_normal())
    assert_equal(fitted.next_uint32(), expected.next_uint32())

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X)
    assert_equal(fresh.get_random_state().state_position(), position)
    var params = model.get_params()
    _ = params.random_state_snapshot.value().next_uint32()
    assert_equal(model.get_params().random_state_snapshot.value().state_position(), position)
    _ = model.set_params(random_state_snapshot=Optional(source.copy())).fit(X)
    assert_equal(model.get_random_state().state_position(), source.state_position())
    with assert_raises(contains="specify only one"):
        _ = model.set_params(random_state=Optional[Int](0))
    assert_equal(model.get_random_state().state_position(), source.state_position())
    with assert_raises(contains="specify only one"):
        _ = IterativeImputer(random_state=0, random_state_snapshot=source.copy())
    params.random_state_snapshot = None
    params.random_state = 0
    _ = model.set_params(params).fit(X)
    assert_equal(model.get_random_state().state_position(), 624)


def main() raises:
    check_integer_input()
    check_boolean_input()
    check_posterior()
    check_initial_random_snapshot()
    var missing = Float64("nan")
    var X = nm.zeros[DType.float64](nm.Shape(4, 2))
    for i in range(4):
        X.unsafe_set(2 * i, Float64(i + 1))
        X.unsafe_set(2 * i + 1, Float64(2 * (i + 1)))
    X.unsafe_set(3, missing)
    var reversed = X.view_with_layout(nm.Shape(4, 2), nm.Strides(-2, 1), 6)

    var base = BayesianRidge(max_iter=80)
    var y = nm.ones[DType.float64](nm.Shape(4))
    _ = base.fit(nm.ones[DType.float64](nm.Shape(4, 2)), y)
    var model = IterativeImputer(base.copy(), add_indicator=True, random_state=42)
    var params = model.get_params()
    assert_true(base.__sklearn_is_fitted__())
    assert_false(params.estimator.value().__sklearn_is_fitted__())
    assert_equal(params.estimator.value().max_iter, 80)
    with assert_raises():
        _ = model.transform(X)
    with assert_raises():
        _ = model.get_feature_names_out()

    var names: List[String] = ["distance", "duration"]
    model.fit_named(reversed, names)
    var expected_names: List[String] = [
        "distance", "duration", "missingindicator_duration",
    ]
    assert_equal(model.get_feature_names_out(), expected_names)
    assert_false(Bool(model.initial_imputer_.indicator_))
    assert_equal(model.indicator_.value().features_, List[Int](length=1, fill=1))
    assert_true(Bool(model.random_state_))
    with assert_raises():
        var wrong_names: List[String] = ["distance", "time"]
        _ = model.get_feature_names_out(wrong_names^)
    var result = model.transform(reversed)
    assert_equal(result.shape[0], 4)
    assert_equal(result.shape[1], 3)
    assert_equal(result.unsafe_get(6), 2)
    assert_true(abs(result.unsafe_get(7) - 4) < 1e-5)
    assert_equal(result.unsafe_get(8), 1)
    assert_true(isnan(X.unsafe_get(3)))

    # A failed fit preserves the last committed sequence and fitted metadata.
    with assert_raises():
        _ = model.fit(nm.zeros[DType.float64](nm.Shape(0, 2)))
    with assert_raises():
        _ = model.transform(nm.zeros[DType.float64](nm.Shape(4, 3)))
    assert_equal(model.get_feature_names_out(), expected_names)
    var copied = model.copy()
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(Bool(fresh.random_state_))
    assert_equal(len(fresh.imputation_sequence_), 0)
    assert_equal(fresh.get_params().random_state.value(), 42)
    _ = model.set_params(max_iter=0).fit(X)
    assert_equal(model.n_iter_, 0)
    assert_equal(len(model.imputation_sequence_), 0)
    assert_equal(model.transform(X).unsafe_get(4), 16.0 / 3.0)
    assert_true(abs(copied.transform(X).unsafe_get(4) - 4) < 1e-5)

    var wrong_bounds = IterativeImputer(
        min_value=IterativeBound(List[Float64](length=1, fill=0.0)),
    )
    with assert_raises():
        _ = wrong_bounds.fit(X)
    var inverted_bounds = IterativeImputer(
        min_value=IterativeBound(Float64(1)), max_value=IterativeBound(Float64(1)),
    )
    with assert_raises():
        _ = inverted_bounds.fit(X)
    var invalid_order = IterativeImputer(imputation_order="unknown")
    with assert_raises():
        _ = invalid_order.fit(X)
    var invalid_strategy = IterativeImputer(initial_strategy="callable")
    with assert_raises():
        _ = invalid_strategy.fit(X)
    var invalid_neighbors = IterativeImputer(n_nearest_features=0)
    with assert_raises():
        _ = invalid_neighbors.fit(X)
    var invalid_iters = IterativeImputer(max_iter=-1)
    with assert_raises():
        _ = invalid_iters.fit(X)
    var invalid_seed = IterativeImputer(random_state=-1)
    with assert_raises():
        _ = invalid_seed.fit(X)
    print("PASS: iterative imputer lifecycle, floating, integer and Boolean inputs, and named metadata")
