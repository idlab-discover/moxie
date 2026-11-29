from std.testing import assert_almost_equal, assert_equal, assert_false, assert_raises
from numojo import Item, NDArray, NDArrayStrides, Shape, zeros
from moxie.base import clone
from moxie.decomposition import MiniBatchSparsePCA, SparsePCA


def check_batch[dtype: DType](X: NDArray[dtype]) raises:
    var U = zeros[dtype](Shape(4, 2))
    var V = zeros[dtype](Shape(2, 3))
    V[Item(0, 0)] = -2
    V[Item(1, 0)] = 5
    var model = SparsePCA[dtype](
        2, U_init=U^, V_init=V.view(), max_iter=0, ridge_alpha=0, random_state=7,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.inverse_transform(zeros[dtype](Shape(4, 2)))
    with assert_raises(contains="NotFittedError"):
        _ = model.get_feature_names_out()
    V[Item(0, 0)] = 0
    var params = model.get_params()
    params.V_init.value()[Item(0, 0)] = 0

    var code: NDArray[dtype] = model.fit_transform(X)
    assert_equal(model.components_.item(0, 0), 1)
    assert_equal(model.components_.item(1, 0), 1)
    assert_equal(model.mean_.item(0), 1)
    assert_equal(model.n_components_, 2)
    assert_equal(model.get_n_features_in(), 3)
    assert_equal(model.n_iter_, 0)
    assert_equal(len(model.error_), 0)
    assert_equal(code.shape, Shape(4, 2))
    # The minimum-norm solution divides the centered first coordinate between
    # the two identical loadings. Tiny positive ridge must stay well defined.
    assert_almost_equal(Float64(code.item(0, 0)), -0.5, atol=2e-6)
    assert_almost_equal(Float64(code.item(0, 1)), -0.5, atol=2e-6)
    model.ridge_alpha = 1e-20
    var tiny: NDArray[dtype] = model.transform(X)
    assert_almost_equal(Float64(tiny.item(0, 0)), -0.5, atol=2e-6)
    assert_almost_equal(Float64(tiny.item(0, 1)), -0.5, atol=2e-6)
    var restored: NDArray[dtype] = model.inverse_transform(code)
    assert_almost_equal(Float64(restored.item(0, 0)), 0.0, atol=2e-6)
    assert_almost_equal(Float64(restored.item(0, 1)), 3.0, atol=2e-6)
    assert_equal(model.get_feature_names_out()[1], "sparsepca1")
    with assert_raises(contains="length equal"):
        _ = model.get_feature_names_out(List[String](["only"]))
    with assert_raises(contains="feature count"):
        _ = model.transform(zeros[dtype](Shape(1, 2)))
    with assert_raises(contains="component count"):
        _ = model.inverse_transform(X)
    with assert_raises(contains="native array output only"):
        model.set_output(transform="pandas")
    model.set_output(transform="default")

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    _ = fresh.fit(X)
    assert_equal(fresh.components_.item(0, 0), 1)
    params.U_init = None
    params.V_init = None
    params.n_components = 1
    params.ridge_alpha = 0.1
    var new_input = zeros[dtype](Shape(3, 2))
    _ = model.set_params(params).fit(new_input)
    assert_equal(model.n_components_, 1)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.mean_.item(0), 0)
    var bad = new_input.copy()
    var zero = Scalar[dtype](0)
    bad[Item(0, 0)] = zero / zero
    with assert_raises(contains="finite"):
        _ = model.fit(bad)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.n_components_, 1)


def check_online[dtype: DType](X: NDArray[dtype]) raises:
    var model = MiniBatchSparsePCA[dtype](
        2, alpha=0.1, batch_size=3, max_iter=3, shuffle=True, random_state=7,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.transform(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.inverse_transform(zeros[dtype](Shape(4, 2)))
    # Columns in reverse order with a positive initial offset.
    var view = X.view_with_layout(Shape(4, 3), NDArrayStrides(3, -1), 2)
    var code: NDArray[dtype] = model.fit_transform(view)
    assert_equal(model.get_n_features_in(), 3)
    assert_equal(model.n_components_, 2)
    assert_equal(model.mean_.item(2), 1)
    assert_equal(model.get_feature_names_out()[1], "minibatchsparsepca1")
    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var second: NDArray[dtype] = fresh.fit(view).transform(view)
    for i in range(code.size):
        assert_equal(code.unsafe_get(i), second.unsafe_get(i))
    var params = model.get_params()
    params.batch_size = 0
    with assert_raises(contains="batch_size"):
        _ = model.set_params(params).fit(X)
    assert_equal(model.n_components_, 2)
    params.batch_size = 3
    params.ridge_alpha = -1
    with assert_raises(contains="ridge_alpha"):
        _ = model.set_params(params).fit(X)


def contracts[dtype: DType]() raises:
    var X = zeros[dtype](Shape(4, 3))
    for row in range(4):
        X[Item(row, 0)] = Scalar[dtype](row % 2 * 2)
        X[Item(row, 1)] = 3
        X[Item(row, 2)] = Scalar[dtype](row + 2)
    check_batch(X)
    check_online(X)
    assert_equal(X.item(0, 0), 0)
    assert_equal(X.item(0, 2), 2)
    assert_equal(X.item(3, 2), 5)


def main() raises:
    contracts[DType.float32]()
    contracts[DType.float64]()
    print("PASS: SparsePCA and MiniBatchSparsePCA Float32/Float64 contracts")
