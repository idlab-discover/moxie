from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSCanonical, PLSRegression
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray, Shape
from std.testing import assert_raises


def emit[dtype: DType](name: String, values: NDArray[dtype]) raises:
    var line = name
    for i in range(values.size):
        line += "|" + String(Float64(values.unsafe_get(i)))
    print(line)


def check[flavor: Int, dtype: DType](var model: _PLS[flavor, dtype]) raises:
    var X = NDArray[dtype](Shape(3, 1))
    var single = NDArray[dtype](Shape(3, 1))
    var wide = NDArray[dtype](Shape(3, 2))
    for row in range(3):
        X.unsafe_set(row, Scalar[dtype](2 * row + 1))
        single.unsafe_set(row, Scalar[dtype](4 * row + 3))
        wide.unsafe_set(2 * row, Scalar[dtype](row + 1))
        wide.unsafe_set(2 * row + 1, Scalar[dtype](10 * row + 2))

    for mode in ["dense", "table", "borrowed", "too_narrow"]:
        var x_query = X.copy()
        var targets = wide.copy()
        if mode == "too_narrow":
            _ = model.fit(X, wide)
            targets = single.copy()
        else:
            _ = model.fit(X, single)

        var key = model.name() + "|" + String(dtype) + "|" + mode
        if mode == "table":
            var table = ColumnTable(targets, ["a", "b"])
            with assert_raises(contains="ValueError: y has "):
                _ = model.transform_table(x_query, table, copy=False)
            targets = table.values().copy()
        else:
            with assert_raises(contains="ValueError: y has "):
                if mode == "borrowed":
                    _ = model.transform(x_query, targets)
                else:
                    _ = model.transform(x_query, targets, copy=False)
        emit(key + "|X", x_query)
        emit(key + "|y", targets)


def main() raises:
    check(PLSRegression[DType.float32](n_components=1))
    check(PLSCanonical[DType.float32](n_components=1))
    check(CCA[DType.float32](n_components=1))
    check(PLSRegression(n_components=1))
    check(PLSCanonical(n_components=1))
    check(CCA(n_components=1))
