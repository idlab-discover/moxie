"""Dense coding, parameter and layout contracts."""
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from std.math import abs
from std.utils.numerics import inf
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.decomposition import SparseCoder, sparse_encode


def check[dtype: DType]() raises:
    var d = zeros[dtype](Shape(2, 3))
    d.unsafe_set(0, 1)
    d.unsafe_set(4, 1)
    var x = zeros[dtype](Shape(2, 3))
    x.unsafe_set(0, 3)
    x.unsafe_set(1, -2)
    var model = SparseCoder[dtype](d, transform_algorithm="threshold")
    var vector = zeros[dtype](Shape(3))
    var tensor = zeros[dtype](Shape(2, 1, 3))
    with assert_raises(contains="expected a dense rank-2 matrix"):
        _ = model.transform(vector)
    with assert_raises(contains="expected a dense rank-2 matrix"):
        _ = model.transform(tensor)
    var z = model.transform(x)  # Stateless transform before fit is intentional.
    assert_equal(z.unsafe_get(0), 2)
    assert_equal(z.unsafe_get(1), -1)
    assert_equal(model.inverse_transform(z).unsafe_get(0), 2)
    model.fit(x)
    assert_equal(model.n_components_, 2)
    assert_equal(model.n_features_in_, 3)
    assert_equal(model.get_feature_names_out()[0], "sparsecoder0")
    with assert_raises(contains="expected a dense rank-2 matrix"):
        _ = model.transform(vector)
    with assert_raises(contains="expected a dense rank-2 matrix"):
        _ = model.transform(tensor)
    d.unsafe_set(0, 99)
    assert_equal(model.dictionary.unsafe_get(0), 1)
    var fitted_copy = model.copy()
    assert_true(fitted_copy.__sklearn_is_fitted__())
    assert_equal(fitted_copy.get_n_features_in(), 3)
    assert_equal(fitted_copy.get_feature_names_out(), model.get_feature_names_out())
    assert_equal(fitted_copy.transform(x).unsafe_get(0), 2)
    fitted_copy.dictionary.unsafe_set(0, 2)
    assert_equal(fitted_copy.transform(x).unsafe_get(0), 5)
    assert_equal(model.transform(x).unsafe_get(0), 2)
    var c = clone(model)
    assert_false(c.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = c.get_feature_names_out()
    assert_equal(c.transform(x).unsafe_get(0), 2)
    var params = c.get_params()
    params.transform_alpha = 0.0
    c.set_params(params)
    assert_equal(c.fit_transform(x).unsafe_get(0), 3)
    c.set_params(positive_code=True)
    assert_equal(c.transform(x).unsafe_get(1), 0)
    var reversed = x.view_with_layout(Shape(2, 3), NDArrayStrides(-3, 1), 3)
    assert_equal(c.transform(reversed).unsafe_get(2), 3)
    with assert_raises(contains="ValueError: X has 4 features, but SparseCoder is expecting 3 features as input."):
        _ = model.transform(zeros[dtype](Shape(1, 4)))
    with assert_raises(contains="wrong code component count"):
        _ = model.inverse_transform(zeros[dtype](Shape(1, 3)))
    with assert_raises(contains="alpha must be finite and nonnegative"):
        _ = sparse_encode(x, d, algorithm="threshold", alpha=-1.0)
    with assert_raises(contains="cov must have shape"):
        _ = sparse_encode(x, d, algorithm="threshold", cov=zeros[dtype](Shape(1, 1)))
    with assert_raises(contains="insufficient samples"):
        _ = sparse_encode(zeros[dtype](Shape(0, 3)), d, algorithm="threshold")
    x.unsafe_set(0, inf[dtype]())
    with assert_raises(contains="input must be finite"):
        _ = model.transform(x)
    x.unsafe_set(0, 3)

    _ = model.set_params(split_sign=True)
    var split: NDArray[dtype] = clone(model).transform(x)
    assert_equal(split.shape, Shape(2, 4))
    assert_equal(split.unsafe_get(0), 2)
    assert_equal(split.unsafe_get(1), 0)
    assert_equal(split.unsafe_get(2), 0)
    assert_equal(split.unsafe_get(3), 1)
    var refit: NDArray[dtype] = model.fit_transform(x)
    assert_equal(refit.shape, split.shape)
    var reconstructed: NDArray[dtype] = model.inverse_transform(refit)
    assert_equal(reconstructed.shape, x.shape)
    assert_equal(reconstructed.unsafe_get(0), 2)
    assert_equal(reconstructed.unsafe_get(1), -1)
    assert_equal(model.get_feature_names_out(), [String("sparsecoder0"), "sparsecoder1"])


def lasso_cd[dtype: DType]() raises:
    var dictionary = zeros[dtype](Shape(2, 3))
    dictionary.unsafe_set(0, 1)
    dictionary.unsafe_set(4, 1)
    var x = zeros[dtype](Shape(2, 3))
    x.unsafe_set(0, 3)
    x.unsafe_set(1, -2)
    x.unsafe_set(3, -4)
    x.unsafe_set(4, 5)
    var reversed = x.view_with_layout(Shape(2, 3), NDArrayStrides(-3, 1), 3)
    var gram_buffer = zeros[dtype](Shape(3, 3))
    gram_buffer.unsafe_set(4, 1)
    gram_buffer.unsafe_set(8, 1)
    var gram = gram_buffer.view_with_layout(Shape(2, 2), NDArrayStrides(3, 1), 4)
    var init_buffer = zeros[dtype](Shape(2, 2))
    init_buffer.unsafe_set(2, 2)
    var init = init_buffer.view_with_layout(Shape(2, 2), NDArrayStrides(-2, 1), 2)
    var code = sparse_encode(reversed, dictionary, gram=gram.view(), init=init.view(), algorithm="lasso_cd")
    assert_equal(code.shape, Shape(2, 2))
    assert_equal(code.unsafe_get(0), -3)
    assert_equal(code.unsafe_get(1), 4)
    assert_equal(code.unsafe_get(2), 2)
    assert_equal(code.unsafe_get(3), -1)
    assert_equal(init_buffer.unsafe_get(2), 2)
    assert_equal(gram_buffer.unsafe_get(8), 1)

    var model = SparseCoder[dtype](dictionary, transform_algorithm="lasso_cd")
    var cold = sparse_encode(x, dictionary, max_iter=0, algorithm="lasso_cd")
    assert_equal(cold.shape, Shape(2, 2))
    for i in range(cold.size):
        assert_equal(cold.unsafe_get(i), 0)
    init_buffer.unsafe_set(3, -3)
    var warm = sparse_encode(
        reversed, dictionary, gram=gram.view(), init=init.view(),
        max_iter=0, algorithm="lasso_cd", positive=True,
    )
    assert_equal(warm.unsafe_get(0), 2)
    assert_equal(warm.unsafe_get(1), -3)
    assert_equal(warm.unsafe_get(2), 0)
    warm.unsafe_set(0, 10)
    assert_equal(init_buffer.unsafe_get(2), 2)
    _ = model.set_params(transform_max_iter=0)
    var cold_transform = model.transform(x)
    for i in range(cold_transform.size):
        assert_equal(cold_transform.unsafe_get(i), 0)
    _ = model.set_params(transform_max_iter=1000)
    assert_equal(model.transform(x).unsafe_get(1), -1)
    var serial = sparse_encode(x, dictionary, algorithm="lasso_cd", n_jobs=2)
    assert_equal(serial.unsafe_get(1), -1)
    _ = model.set_params(positive_code=True).fit(x)
    assert_equal(model.n_features_in_, 3)
    assert_equal(model.transform(x).unsafe_get(1), 0)
    assert_equal(clone(model).transform(x).unsafe_get(3), 4)

    var singleton = x.view_with_layout(Shape(1, 3), NDArrayStrides(3, 1), 0)
    var vector = zeros[dtype](Shape(2))
    var single_code = sparse_encode(singleton, dictionary, init=vector.view(), algorithm="lasso_cd")
    assert_equal(single_code.shape, Shape(1, 2))
    assert_equal(single_code.unsafe_get(0), 2)
    vector.unsafe_set(1, 5)
    var reversed_vector = vector.view_with_layout(Shape(2), NDArrayStrides(-1), 1)
    var single_warm = sparse_encode(
        singleton, dictionary, init=reversed_vector^, max_iter=0, algorithm="lasso_cd",
    )
    assert_equal(single_warm.shape, Shape(1, 2))
    assert_equal(single_warm.unsafe_get(0), 5)
    assert_equal(single_warm.unsafe_get(1), 0)
    with assert_raises(contains="init must have shape"):
        _ = sparse_encode(x, dictionary, init=vector.view(), algorithm="lasso_cd")
    init_buffer.unsafe_set(0, inf[dtype]())
    with assert_raises(contains="init must be finite"):
        _ = sparse_encode(x, dictionary, init=init.view(), algorithm="lasso_cd")
    with assert_raises(contains="init must be finite"):
        _ = sparse_encode(x, dictionary, init=init.view(), max_iter=0, algorithm="lasso_cd")
    with assert_raises(contains="gram must have shape"):
        _ = sparse_encode(x, dictionary, gram=vector.view(), max_iter=0, algorithm="lasso_cd")
    x.unsafe_set(0, inf[dtype]())
    with assert_raises(contains="input must be finite"):
        _ = sparse_encode(x, dictionary, check_input=False, algorithm="lasso_cd")


def omp[dtype: DType]() raises:
    var dictionary = zeros[dtype](Shape(2, 3))
    dictionary.unsafe_set(0, 2)
    dictionary.unsafe_set(4, 1)
    var x = zeros[dtype](Shape(2, 3))
    x.unsafe_set(0, 3)
    x.unsafe_set(1, -4)
    x.unsafe_set(4, -5)
    var model = SparseCoder[dtype](dictionary)
    var default_code = model.transform(x)
    assert_equal(default_code.shape, Shape(2, 2))
    assert_equal(default_code.unsafe_get(0), 1.5)
    assert_equal(default_code.unsafe_get(1), 0)
    assert_equal(default_code.unsafe_get(3), -5)
    _ = model.set_params(transform_n_nonzero_coefs=Optional(2)).fit(x)
    assert_equal(clone(model).transform(x).unsafe_get(1), -4)

    var gram_storage = zeros[dtype](Shape(3, 3))
    gram_storage.unsafe_set(4, 4)
    gram_storage.unsafe_set(8, 1)
    var gram = gram_storage.view_with_layout(Shape(2, 2), NDArrayStrides(3, 1), 4)
    var cov_storage = zeros[dtype](Shape(2, 2))
    cov_storage.unsafe_set(0, -8)
    cov_storage.unsafe_set(1, 12)
    cov_storage.unsafe_set(2, 7)
    var cov = cov_storage.view_with_layout(Shape(2, 2), NDArrayStrides(2, -1), 1)
    var code = sparse_encode(x, dictionary, algorithm="omp", n_nonzero_coefs=2,
        gram=gram.view(), cov=cov.view(), copy_cov=False, check_input=False)
    assert_equal(code.unsafe_get(0), 3)
    assert_equal(code.unsafe_get(1), 0)
    assert_equal(code.unsafe_get(2), -2)
    assert_equal(code.unsafe_get(3), 7)
    assert_equal(cov_storage.unsafe_get(0), -8)
    assert_equal(cov_storage.unsafe_get(1), 12)
    assert_equal(gram_storage.unsafe_get(4), 4)

    with assert_raises(contains="Positive constraint not supported for 'omp'"):
        _ = sparse_encode(x, dictionary, algorithm="omp", positive=True)
    with assert_raises(contains="cannot exceed the number of atoms"):
        _ = sparse_encode(x, dictionary, algorithm="omp", n_nonzero_coefs=3)
    with assert_raises(contains="gram must have shape"):
        _ = sparse_encode(x, dictionary, algorithm="omp", gram=x.view())
    with assert_raises(contains="cov must have shape"):
        _ = sparse_encode(x, dictionary, algorithm="omp", cov=x.view())
    cov_storage.unsafe_set(0, inf[dtype]())
    with assert_raises(contains="OMP: input cov contains NaN or infinity"):
        _ = sparse_encode(x, dictionary, algorithm="omp", cov=cov.view())
    var reversed = x.view_with_layout(Shape(2, 3), NDArrayStrides(-3, 1), 3)
    assert_equal(model.transform(reversed).unsafe_get(1), -5)


def least_angle[dtype: DType]() raises:
    var dictionary = zeros[dtype](Shape(2, 3))
    dictionary.unsafe_set(0, 1)
    dictionary.unsafe_set(4, 1)
    var x = zeros[dtype](Shape(1, 3))
    x.unsafe_set(0, 3)
    x.unsafe_set(1, -2)
    var default_code: NDArray[dtype] = sparse_encode(x, dictionary)
    assert_equal(default_code.shape, Shape(1, 2))
    assert_equal(default_code.unsafe_get(0), 2)
    assert_true(abs(default_code.unsafe_get(1) + 1) <= 1e-6)
    var positive = sparse_encode(x, dictionary, positive=True)
    assert_true(abs(positive.unsafe_get(0) - 1.2) <= 1e-6)
    assert_equal(positive.unsafe_get(1), 0)
    var lar = sparse_encode(x, dictionary, algorithm="lars", max_iter=0)
    assert_equal(lar.unsafe_get(0), 1)
    assert_equal(lar.unsafe_get(1), 0)
    var capped = sparse_encode(x, dictionary, max_iter=0, alpha=0.0)
    assert_equal(capped.unsafe_get(0), 0)

    var gram_buffer = zeros[dtype](Shape(3, 3))
    gram_buffer.unsafe_set(4, 1)
    gram_buffer.unsafe_set(8, 1)
    var gram = gram_buffer.view_with_layout(Shape(2, 2), NDArrayStrides(3, 1), 4)
    var cov_buffer = zeros[dtype](Shape(2, 2))
    cov_buffer.unsafe_set(1, -2)
    cov_buffer.unsafe_set(3, 3)
    var cov = cov_buffer.view_with_layout(Shape(2, 1), NDArrayStrides(-2, 1), 3)
    var supplied = sparse_encode(
        x, dictionary, gram=gram.view(), cov=cov.view(), copy_cov=False,
        init=x.view(), n_jobs=2, check_input=False,
    )
    assert_equal(supplied.unsafe_get(0), 2)
    assert_true(abs(supplied.unsafe_get(1) + 1) <= 1e-6)
    assert_equal(cov_buffer.unsafe_get(1), -2)
    assert_equal(cov_buffer.unsafe_get(3), 3)
    assert_equal(gram_buffer.unsafe_get(4), 1)
    assert_equal(gram_buffer.unsafe_get(8), 1)
    with assert_raises(contains="Positive constraint not supported for 'lars'"):
        _ = sparse_encode(x, dictionary, algorithm="lars", positive=True)
    with assert_raises(contains="gram must have shape"):
        _ = sparse_encode(x, dictionary, gram=x.view())
    with assert_raises(contains="cov must have shape"):
        _ = sparse_encode(x, dictionary, cov=x.view())
    cov_buffer.unsafe_set(1, inf[dtype]())
    with assert_raises(contains="LARS: input cov contains NaN or infinity"):
        _ = sparse_encode(x, dictionary, cov=cov.view(), check_input=False)

    var model = SparseCoder[dtype](dictionary, transform_algorithm="lars")
    _ = model.fit(x)
    var copied = clone(model)
    assert_false(copied.__sklearn_is_fitted__())
    assert_equal(copied.transform(x).unsafe_get(0), 1)
    _ = copied.set_params(transform_algorithm="lasso_lars")
    assert_equal(copied.fit_transform(x).unsafe_get(0), 2)


def single_sample_covariance[dtype: DType]() raises:
    var dictionary = zeros[dtype](Shape(2, 2))
    dictionary.unsafe_set(0, 1)
    dictionary.unsafe_set(3, 1)
    var x = zeros[dtype](Shape(1, 2))
    var storage = zeros[dtype](Shape(4))
    storage.unsafe_set(1, -4)
    storage.unsafe_set(3, 2)
    var cov: Optional[NDArray[dtype]] = storage.view_with_layout(
        Shape(2), NDArrayStrides(-2), 3,
    )
    var threshold = sparse_encode(x, dictionary, algorithm="threshold", cov=cov)
    assert_equal(threshold.shape, Shape(1, 2))
    assert_equal(threshold.unsafe_get(0), 1)
    assert_equal(threshold.unsafe_get(1), -3)
    var omp = sparse_encode(x, dictionary, algorithm="omp", cov=cov, copy_cov=False)
    assert_equal(omp.shape, Shape(1, 2))
    assert_equal(omp.unsafe_get(0), 0)
    assert_equal(omp.unsafe_get(1), -4)
    assert_equal(storage.unsafe_get(1), -4)
    assert_equal(storage.unsafe_get(3), 2)

    for algorithm in [String("threshold"), "omp"]:
        with assert_raises(contains="cov must have shape"):
            _ = sparse_encode(dictionary, dictionary, algorithm=algorithm, cov=cov)
        with assert_raises(contains="cov must have shape"):
            _ = sparse_encode(x, dictionary, algorithm=algorithm, cov=storage.view())
    for algorithm in [String("lars"), "lasso_lars"]:
        with assert_raises(contains="cov must have shape"):
            _ = sparse_encode(x, dictionary, algorithm=algorithm, cov=cov)

    storage.unsafe_set(1, inf[dtype]())
    with assert_raises(contains="input must be finite"):
        _ = sparse_encode(x, dictionary, algorithm="threshold", cov=cov)
    with assert_raises(contains="OMP: input cov contains NaN or infinity"):
        _ = sparse_encode(x, dictionary, algorithm="omp", cov=cov)


def main() raises:
    single_sample_covariance[DType.float32]()
    single_sample_covariance[DType.float64]()
    check[DType.float32]()
    check[DType.float64]()
    lasso_cd[DType.float32]()
    lasso_cd[DType.float64]()
    omp[DType.float32]()
    omp[DType.float64]()
    least_angle[DType.float32]()
    least_angle[DType.float64]()
    print("PASS: all five sparse coding contracts in Float32 and Float64")
