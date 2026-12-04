from numojo import NDArray, Item, Shape, NDArrayStrides, zeros
from moxie.kernel_approximation._features import validate_matrix, owned_snapshot, component_width, additive_width, basis_width, check_transform_input, prefixed_feature_names
from moxie.kernel_approximation import RBFSampler
from moxie.utils.validation import FittedState
from moxie.utils._random import RandomState
from std.testing import assert_equal, assert_raises


def contracts[dtype: DType]() raises:
    var x = zeros[dtype](Shape(2, 3))
    x[Item(0, 0)] = 2
    validate_matrix(x, True)
    var saved = owned_snapshot(x)
    var view = x.view()
    view[Item(0, 0)] = 7
    assert_equal(x.item(0, 0), 7)
    assert_equal(saved.item(0, 0), 2)
    comptime Owner = RBFSampler[dtype]
    var state = FittedState()
    try:
        check_transform_input[Owner](state, x)
        raise Error("expected NotFittedError")
    except e:
        assert_equal(String(e), "NotFittedError: This RBFSampler instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    state.record_fit(x.shape[1])
    check_transform_input[Owner](state, x)
    var independent = state.copy()
    state.reset()
    check_transform_input[Owner](independent, x)
    var changed = zeros[dtype](Shape(1, 4))
    try:
        check_transform_input[Owner](independent, changed)
        raise Error("expected ValueError")
    except e:
        assert_equal(String(e), "ValueError: X has 4 features, but RBFSampler is expecting 3 features as input.")
    var names = prefixed_feature_names[Owner](independent, 2, None)
    assert_equal(len(names), 2)
    assert_equal(names[1], "rbfsampler1")
    var supplied: List[String] = ["a", "b", "c"]
    _ = prefixed_feature_names[Owner](independent, 2, supplied^)
    var short: List[String] = ["a"]
    try:
        _ = prefixed_feature_names[Owner](independent, 2, short^)
        raise Error("expected ValueError")
    except e:
        assert_equal(String(e), "ValueError: input_features should have length equal to number of features (3), got 1")
    x[Item(0, 1)] = -1
    validate_matrix(x)
    with assert_raises():
        validate_matrix(x, True)
    var empty = zeros[dtype](Shape(0, 3))
    with assert_raises():
        validate_matrix(empty)
    var vector = zeros[dtype](Shape(3))
    with assert_raises():
        validate_matrix(vector)
    x[Item(0, 1)] = SIMD[dtype, 1](0) / SIMD[dtype, 1](0)
    with assert_raises():
        validate_matrix(x)
    x[Item(0, 1)] = SIMD[dtype, 1](1) / SIMD[dtype, 1](0)
    with assert_raises():
        validate_matrix(x)
    var backing = zeros[dtype](Shape(3, 4))
    var strided = backing.view_with_layout(Shape(2, 2), NDArrayStrides(4, -1), 2)
    validate_matrix(strided)
    var snapshot = owned_snapshot(strided)
    strided[Item(0, 0)] = 9
    assert_equal(snapshot.item(0, 0), 0)


def main() raises:
    contracts[DType.float32]()
    contracts[DType.float64]()
    assert_equal(component_width(100), 100)
    assert_equal(additive_width(3, 1), 3)
    assert_equal(additive_width(3, 2), 9)
    assert_equal(additive_width(3, 3), 15)
    assert_equal(basis_width(2, 100), 2)
    assert_equal(basis_width(100, 2), 2)
    with assert_raises():
        _ = additive_width(Int.MAX, 2)
    with assert_raises():
        _ = additive_width(1, Int.MAX)
    with assert_raises():
        _ = component_width(0)
    with assert_raises():
        _ = basis_width(0, 100)
    var rng = RandomState(42)
    var first = rng.random_sample()
    var reset = RandomState(42)
    assert_equal(first, reset.random_sample())
    var copied = rng.copy()
    assert_equal(rng.standard_normal(), copied.standard_normal())
    with assert_raises():
        _ = RandomState(-1)
    print("PASS: dense feature-map contracts")
