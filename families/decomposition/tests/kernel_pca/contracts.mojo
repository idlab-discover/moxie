"""KernelPCA lifecycle, validation, zero spectra, ownership and layout."""
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.math import abs
from std.utils.numerics import inf
from numojo import NDArray, Shape, zeros, NDArrayStrides
from moxie.base import clone
from moxie.compose import ColumnTable
from moxie.decomposition import KernelPCA


def check[dtype: DType]() raises:
    var x = zeros[dtype](Shape(7, 3))
    for i in range(7):
        for j in range(3): x.unsafe_set(i * 3 + j, Scalar[dtype]((i * 3 + j * j) % 5))
    var m = KernelPCA[dtype](2, kernel="rbf", fit_inverse_transform=True)
    with assert_raises(): _ = m.transform(x)
    with assert_raises(): _ = m.inverse_transform(x)
    var z = m.fit_transform(x)
    assert_equal(z.shape[1], 2)
    var forward_only = KernelPCA[dtype](2, kernel="rbf")
    _ = forward_only.fit_transform(x)
    # sklearn raises NotFittedError when the inverse map was never requested.
    with assert_raises(contains="NotFittedError: The fit_inverse_transform parameter was not set"):
        _ = forward_only.inverse_transform(z)
    assert_equal(m.get_feature_names_out()[1], "kernelpca1")
    assert_true(m.eigenvalues_.value().unsafe_get(0) >= m.eigenvalues_.value().unsafe_get(1))
    var first = m.X_fit_.value().unsafe_get(0)
    x.unsafe_set(0, 100)
    assert_equal(m.X_fit_.value().unsafe_get(0), first)
    x.unsafe_set(0, first)
    var fitted_copy = m.copy()
    var preimage = m.inverse_transform(z)
    var copied_preimage = fitted_copy.inverse_transform(z)
    for i in range(preimage.size):
        assert_equal(copied_preimage.unsafe_get(i), preimage.unsafe_get(i))
    ref training_copy = fitted_copy.X_fit_.value()
    training_copy.unsafe_set(0, first + 1)
    assert_equal(m.X_fit_.value().unsafe_get(0), first)
    var first_dual = m.dual_coef_.value().unsafe_get(0)
    ref dual_copy = fitted_copy.dual_coef_.value()
    dual_copy.unsafe_set(0, first_dual + 1)
    assert_equal(m.dual_coef_.value().unsafe_get(0), first_dual)
    var c = clone(m)
    assert_false(c.__sklearn_is_fitted__())
    var params = c.get_params()
    params.kernel = "linear"
    params.n_components = 1
    c.set_params(params)
    c.fit(x)
    assert_equal(c.eigenvalues_.value().size, 1)
    c.set_params(kernel="rbf")
    c.fit(x.view_with_layout(Shape(7, 3), NDArrayStrides(-3, 1), 18))
    assert_equal(c.n_features_in_, 3)
    m.fit(x)
    var again = m.fit_transform(x)
    for i in range(z.size): assert_true(abs(Float64(z.unsafe_get(i) - again.unsafe_get(i))) < 1e-5)
    with assert_raises(): _ = m.transform(zeros[dtype](Shape(2, 4)))
    with assert_raises(): _ = m.inverse_transform(zeros[dtype](Shape(2, 4)))
    var bad = KernelPCA[dtype](0)
    with assert_raises(): bad.fit(x)
    bad = KernelPCA[dtype](2, eigen_solver="invalid")
    with assert_raises(): bad.fit(x)
    bad = KernelPCA[dtype](2, copy_X=False)
    with assert_raises(): bad.fit(x)
    bad = KernelPCA[dtype](2, alpha=-1)
    with assert_raises(): bad.fit(x)
    bad = KernelPCA[dtype](2, kernel="precomputed", fit_inverse_transform=True)
    with assert_raises(): bad.fit(x)
    bad = KernelPCA[dtype](2)
    with assert_raises(): bad.fit(zeros[dtype](Shape(0, 3)))
    x.unsafe_set(0, inf[dtype]())
    with assert_raises(): bad.fit(x)
    var zero = zeros[dtype](Shape(3, 2))
    var all = KernelPCA[dtype]()
    assert_equal(all.fit_transform(zero).shape[1], 0)
    assert_equal(all.transform(zero).shape[1], 0)
    var keep = KernelPCA[dtype](3)
    assert_equal(keep.fit_transform(zero).shape[1], 3)
    var indefinite = zeros[dtype](Shape(3, 3))
    for i in range(3): indefinite.unsafe_set(i * 3 + i, -1)
    var pre = KernelPCA[dtype](kernel="precomputed")
    with assert_raises(): pre.fit(indefinite)
    with assert_raises(): _ = keep.inverse_transform(zero)


def check_named[dtype: DType]() raises:
    var x = zeros[dtype](Shape(5, 2))
    for i in range(x.size):
        x.unsafe_set(i, Scalar[dtype]((i * i) % 7))
    var names: List[String] = ["width", "height"]
    var table = ColumnTable(x, names)
    var reordered_names: List[String] = ["height", "width"]
    var reordered = ColumnTable(x, reordered_names)
    var mixed = table.copy()
    mixed.add_strings("label", ["a", "b", "a", "c", "b"])

    var model = KernelPCA[dtype](2, kernel="rbf")
    with assert_raises(contains="NotFittedError: This KernelPCA instance is not fitted yet."):
        _ = model.transform(table)
    var projected = model.fit(table).transform(table)
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.get_feature_names_out(names.copy()), ["kernelpca0", "kernelpca1"])
    var positional = model.transform(x)
    var added = ColumnTable(zeros[dtype](Shape(5, 0)), [])
    for column in range(2):
        var values = zeros[DType.int64](Shape(5))
        for row in range(5):
            values.unsafe_set(row, Int64(x.unsafe_get(row * 2 + column)))
        added.add_numeric(names[column], values)
    var added_projection = model.transform(added)
    for i in range(projected.size):
        assert_equal(projected.unsafe_get(i), positional.unsafe_get(i))
        assert_equal(added_projection.unsafe_get(i), positional.unsafe_get(i))
    with assert_raises(contains="feature names should match"):
        _ = model.transform(reordered)
    with assert_raises(contains="input_features is not equal"):
        _ = model.get_feature_names_out(reordered_names^)
    with assert_raises(contains="TypeError"):
        _ = model.fit_transform(mixed)
    x.unsafe_set(0, inf[dtype]())
    with assert_raises(contains="ValueError"):
        _ = model.fit(ColumnTable(x, ["new_width", "new_height"]))
    assert_equal(model.feature_names_in_.value(), names)
    assert_equal(model.transform(table).unsafe_get(0), projected.unsafe_get(0))
    x.unsafe_set(0, 0)

    var clone_model = clone(model)
    assert_false(Bool(clone_model.feature_names_in_))
    var copied_model = model.copy()
    model.feature_names_in_.value()[0] = "changed"
    assert_equal(copied_model.feature_names_in_.value(), names)
    _ = model.fit(x)
    assert_false(Bool(model.feature_names_in_))
    var positional_table = model.transform(reordered)
    for i in range(positional.size):
        assert_equal(positional_table.unsafe_get(i), positional.unsafe_get(i))


def main() raises:
    check[DType.float32]()
    check[DType.float64]()
    check_named[DType.float32]()
    check_named[DType.float64]()
    print("PASS: KernelPCA contracts Float32/Float64")
