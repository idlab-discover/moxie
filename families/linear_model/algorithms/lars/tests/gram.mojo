"""Public Gram least-angle contracts and differential driver."""
from std.math import nan
from std.sys import argv
from std.testing import assert_equal, assert_raises

from moxie.linear_model import lars_path_gram
from numojo import NDArrayStrides, Shape, zeros

from parity_io import Fixture, ResultLine, fixture_lines


def contracts[dtype: DType]() raises:
    var backing = zeros[dtype](Shape(10, 10))
    var gram = backing.view_with_layout(Shape(3, 3), NDArrayStrides(20, 2), 11)
    for i in range(3):
        gram.unsafe_set(i * 22, 1)
    var storage = zeros[dtype](Shape(7))
    var xy = storage.view_with_layout(Shape(3), NDArrayStrides(-2), 5)
    xy.unsafe_set(0, 3)
    xy.unsafe_set(-2, -2)
    xy.unsafe_set(-4, 1)
    var path = lars_path_gram(xy, gram, n_samples=2)
    assert_equal(path.n_iter, 3)
    assert_equal(path.alphas.shape, Shape(4))
    assert_equal(path.coefs.shape, Shape(3, 4))
    assert_equal(path.active, [0, 1, 2])
    assert_equal(path.alphas.unsafe_get(0), 1.5)
    assert_equal(path.coefs.unsafe_get(3), 3)
    assert_equal(path.coefs.unsafe_get(7), -2)
    assert_equal(path.coefs.unsafe_get(11), 1)

    var last = lars_path_gram(xy, gram, n_samples=2, alpha_min=1.25, return_path=False)
    assert_equal(last.coefs.shape, Shape(3))
    assert_equal(last.alphas.shape, Shape(1))
    assert_equal(last.alphas.unsafe_get(0), 1.25)
    assert_equal(last.coefs.unsafe_get(0), 0.5)
    assert_equal(last.n_iter, 1)
    assert_equal(xy.unsafe_get(0), 3)
    assert_equal(xy.unsafe_get(-2), -2)
    assert_equal(xy.unsafe_get(-4), 1)
    for i in range(3):
        for j in range(3):
            assert_equal(gram.unsafe_get(i * 20 + j * 2), Scalar[dtype](1 if i == j else 0))
    assert_equal(len(path.warnings), 0)

    var singular = zeros[dtype](Shape(3, 3))
    var diagnostic = lars_path_gram(xy, singular, n_samples=2)
    assert_equal(diagnostic.n_iter, 0)
    assert_equal(len(diagnostic.warnings), 3)
    assert_equal(diagnostic.warnings[0].category, "ConvergenceWarning")

    with assert_raises(contains="Xy must be a nonempty vector"):
        _ = lars_path_gram(zeros[dtype](Shape(3, 1)), gram, n_samples=2)
    with assert_raises(contains="Gram and Xy shapes do not match"):
        _ = lars_path_gram(xy, zeros[dtype](Shape(3, 2)), n_samples=2)
    with assert_raises(contains="n_samples must be positive"):
        _ = lars_path_gram(xy, gram, n_samples=0)
    with assert_raises(contains="max_iter must be nonnegative"):
        _ = lars_path_gram(xy, gram, n_samples=2, max_iter=-1)
    with assert_raises(contains="alpha_min must be finite and nonnegative"):
        _ = lars_path_gram(xy, gram, n_samples=2, alpha_min=-1)
    with assert_raises(contains="eps must be positive and finite"):
        _ = lars_path_gram(xy, gram, n_samples=2, eps=0)
    with assert_raises(contains="method must be 'lar' or 'lasso'"):
        _ = lars_path_gram(xy, gram, n_samples=2, method="lars")
    with assert_raises(contains="Positive constraint not supported"):
        _ = lars_path_gram(xy, gram, n_samples=2, positive=True)
    xy.unsafe_set(0, nan[dtype]())
    with assert_raises(contains="input Xy contains NaN or infinity"):
        _ = lars_path_gram(xy, gram, n_samples=2)


def evaluate[dtype: DType](fixture: Fixture) raises:
    var path = lars_path_gram(
        fixture.array[dtype]("xy"), fixture.array[dtype]("gram"),
        n_samples=fixture.integer("n_samples"), method=fixture.text("method"),
        positive=fixture.flag("positive"), max_iter=fixture.integer("max_iter"),
        alpha_min=fixture.number("alpha_min"), eps=fixture.number("eps"),
        return_path=fixture.flag("return_path"),
    )
    var active = zeros[DType.int64](Shape(len(path.active)))
    for i in range(len(path.active)):
        active.unsafe_set(i, Int64(path.active[i]))
    var result = ResultLine(fixture.id)
    result.integer("bits", 32 if path.coefs.dtype == DType.float32 else 64)
    result.integer("n_iter", path.n_iter)
    result.integer("warnings", len(path.warnings))
    result.add("active", active)
    result.add("alphas", path.alphas)
    result.add("coefs", path.coefs)
    result.emit()


def main() raises:
    if len(argv()) == 1:
        contracts[DType.float32]()
        contracts[DType.float64]()
        print("PASS: public Gram LARS contracts (Float32 and Float64)")
        return
    for line in fixture_lines():
        var fixture = Fixture(line)
        if fixture.bits == 32:
            evaluate[DType.float32](fixture)
        else:
            evaluate[DType.float64](fixture)
