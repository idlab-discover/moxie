"""Native mini-batch dictionary learning contracts."""
from numojo import NDArray, Shape, NDArrayStrides, Item, arange, zeros
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from moxie.decomposition import (
    IncrementalDecomposition, MiniBatchDictionaryLearning, dict_learning_online,
)


def reject_step[dtype: DType](step: Int, dictionary: NDArray[dtype], cost: Float64) raises:
    raise Error("test callback interruption")


def update[M: IncrementalDecomposition, origin: MutOrigin, x_origin: ImmOrigin](
    ref[origin] model: M, ref[x_origin] X: M.Input,
) raises -> ref[model] M where conforms_to(M.Target, Deinitable):
    return model.partial_fit(X)


def contracts[dtype: DType]() raises:
    var x = arange[dtype](24).reshape(Shape(6, 4))
    var initial = arange[dtype](8).reshape(Shape(2, 4))
    var model = MiniBatchDictionaryLearning[dtype](
        3, alpha=1000, max_iter=2, batch_size=4, dict_init=initial.copy(),
        random_state=42, tol=0, max_no_improvement=None,
    )
    assert_false(model.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError: This MiniBatchDictionaryLearning instance is not fitted yet."):
        _ = model.transform(x)
    with assert_raises(contains="NotFittedError: This MiniBatchDictionaryLearning instance is not fitted yet."):
        _ = model.inverse_transform(x)
    with assert_raises(contains="NotFittedError: This MiniBatchDictionaryLearning instance is not fitted yet."):
        _ = model.get_feature_names_out()

    _ = model.fit(x)
    assert_equal(model.n_steps_, 4)
    assert_equal(model.n_iter_, 2)
    assert_equal(model.n_features_in_, 4)
    assert_equal(model.components_.shape, Shape(3, 4))
    assert_equal(model.get_feature_names_out()[2], "minibatchdictionarylearning2")
    var first = model.components_.copy()
    _ = model.fit(x)
    for i in range(first.size):
        assert_equal(model.components_.unsafe_get(i), first.unsafe_get(i))
    assert_equal(x.item(0, 0), 0)
    assert_equal(x.item(5, 3), 23)
    assert_equal(model.dict_init.value().item(1, 3), 7)

    var params = model.get_params()
    params.dict_init.value()[Item(1, 3)] = 50
    assert_equal(model.dict_init.value().item(1, 3), 7)
    var independent = model.__sklearn_clone__()
    assert_false(independent.__sklearn_is_fitted__())
    assert_equal(independent.batch_size, 4)
    assert_equal(independent.dict_init.value().item(1, 3), 7)
    _ = independent.set_params(params)
    params.dict_init.value()[Item(1, 3)] = 60
    assert_equal(independent.dict_init.value().item(1, 3), 50)

    _ = update(independent, x)
    assert_equal(independent.n_steps_, 1)
    assert_equal(independent.n_iter_, 0)
    _ = independent.partial_fit(x)
    assert_equal(independent.n_steps_, 2)
    with assert_raises(contains="ValueError: X has 3 features, but MiniBatchDictionaryLearning is expecting 4 features as input."):
        _ = independent.partial_fit(zeros[dtype](Shape(1, 3)))
    assert_equal(independent.n_steps_, 2)
    independent.components_ = zeros[dtype](Shape(1, 4))
    with assert_raises(contains="dictionary shape does not match the online statistics"):
        _ = independent.partial_fit(x)

    var callback: Optional[def(Int, NDArray[dtype], Float64) thin raises -> None] = reject_step[dtype]
    _ = model.set_params(callback=callback)
    with assert_raises(contains="test callback interruption"):
        _ = model.fit(x)
    assert_equal(model.n_steps_, 4)
    for i in range(first.size):
        assert_equal(model.components_.unsafe_get(i), first.unsafe_get(i))
    var no_callback: Optional[def(Int, NDArray[dtype], Float64) thin raises -> None] = None
    _ = model.set_params(callback=no_callback, max_iter=0)
    _ = model.fit(x)
    assert_equal(model.n_steps_, 0)
    assert_equal(model.n_iter_, 0)
    assert_equal(model.components_.item(1, 3), 7)
    assert_equal(model.components_.item(2, 3), 0)
    _ = model.partial_fit(x)
    assert_equal(model.n_steps_, 1)

    var bad = MiniBatchDictionaryLearning[dtype](batch_size=0)
    with assert_raises(contains="batch_size must be positive"):
        _ = bad.fit(x)
    var bad_init = MiniBatchDictionaryLearning[dtype](dict_init=zeros[dtype](Shape(2, 3)))
    with assert_raises(contains="dict_init and X have different feature counts"):
        _ = bad_init.partial_fit(x)
    assert_false(bad_init.__sklearn_is_fitted__())
    with assert_raises(contains="Positive constraint not supported"):
        _ = dict_learning_online(x, positive_code=True)
    with assert_raises(contains="random_state"):
        _ = dict_learning_online(x, random_state=-1)
    var dictionary_only = dict_learning_online(x, return_code=False, max_iter=0, random_state=12)
    assert_false(Bool(dictionary_only.code))
    assert_equal(dictionary_only.dictionary.shape, Shape(2, 4))
    var empty_init = MiniBatchDictionaryLearning[dtype](
        dict_init=zeros[dtype](Shape(0, 4)), max_iter=0,
    )
    _ = empty_init.fit(x)
    assert_equal(empty_init.components_.shape, Shape(4, 4))
    assert_equal(empty_init.components_.item(0, 0), 0)

    # Exercise offset and negative row/column strides against an explicit copy.
    var strided = x.view_with_layout(Shape(4, 2), NDArrayStrides(-4, -2), 19)
    var compact = zeros[dtype](strided.shape)
    for i in range(4):
        for j in range(2):
            compact[Item(i, j)] = strided[Item(i, j)]
    var shuffle_options: List[Bool] = [False, True]
    for shuffle in shuffle_options:
        var a = MiniBatchDictionaryLearning[dtype](
            2, max_iter=2, batch_size=3, shuffle=shuffle, random_state=5, transform_algorithm="threshold",
        )
        var b = a.__sklearn_clone__()
        var actual: NDArray[dtype] = a.fit_transform(strided)
        var expected: NDArray[dtype] = b.fit_transform(compact)
        assert_true(actual.shape == expected.shape)
        for i in range(actual.size):
            assert_equal(actual.unsafe_get(i), expected.unsafe_get(i))


def main() raises:
    contracts[DType.float32]()
    contracts[DType.float64]()
    print("PASS: online dictionary dtype, validation, striding, clone and lifecycle contracts")
