from moxie.compose import ColumnTable
from moxie.cross_decomposition import CCA, PLSCanonical, PLSRegression
from moxie.cross_decomposition._pls import _PLS
from numojo import NDArray, NDArrayStrides, Shape


def emit_score[flavor: Int, x_dtype: DType, y_dtype: DType](
    model: _PLS[flavor, x_dtype], name: String,
    X: NDArray[x_dtype], y: NDArray[y_dtype],
    weights: Optional[NDArray[DType.float64]] = None,
):
    try:
        var score = model.score(X, y, sample_weight=weights)
        print(model.name() + "|" + name + "|" + String(score))
    except error:
        print(model.name() + "|" + name + "|" + String(error))


def emit_score[flavor: Int, x_dtype: DType, y_dtype: DType](
    model: _PLS[flavor, x_dtype], name: String,
    X: ColumnTable[x_dtype], y: ColumnTable[y_dtype],
    weights: Optional[NDArray[DType.float64]] = None,
):
    try:
        var score = model.score(X, y, sample_weight=weights)
        print(model.name() + "|" + name + "|" + String(score))
    except error:
        print(model.name() + "|" + name + "|" + String(error).replace("\n", "\\n"))


def check_score[flavor: Int](var model: _PLS[flavor]) raises:
    var X = NDArray[DType.float64](Shape(3, 1))
    var y = NDArray[DType.float64](Shape(3))
    for row in range(3):
        var x = Float64(row - 1)
        X.unsafe_set(row, x)
        y.unsafe_set(row, 4.0 * x)
    var invalid_target = y.copy()
    invalid_target.unsafe_set(0, Float64("nan"))
    emit_score(model, "unfitted_invalid_target", X, invalid_target)
    _ = model.fit(X, y)
    emit_score(model, "invalid_target", X, invalid_target)

    var short_target = NDArray[DType.float64](Shape(2))
    short_target.unsafe_set(0, Float64("nan"))
    short_target.unsafe_set(1, 0.0)
    var short_weights = short_target.reshape(Shape(2, 1))
    emit_score(model, "short_target", X, short_target)
    emit_score(model, "short_weights", X, invalid_target, short_weights.copy())
    emit_score(model, "both_short", X, short_target, short_weights^)

    var column_weights = y.reshape(Shape(3, 1))
    emit_score(model, "column_weights", X, y, column_weights.copy())
    column_weights.unsafe_set(0, Float64("nan"))
    emit_score(model, "nonfinite_column_weights", X, y, column_weights^)
    emit_score(model, "rank_three_weights", X, y, y.reshape(Shape(3, 1, 1)))
    emit_score(model, "rank_three_target", X, y.reshape(Shape(3, 1, 1)))
    var empty_features = NDArray[DType.float64](Shape(3, 0))
    emit_score(model, "empty_target_features", X, empty_features)
    emit_score(model, "empty_weight_features", X, y, empty_features^)
    var scalar = NDArray[DType.float64](Shape())
    emit_score(model, "scalar_target", X, scalar)
    emit_score(model, "scalar_weights", X, y, scalar^)

    var weights = NDArray[DType.float64](Shape(3))
    weights.unsafe_set(0, 0.0)
    weights.unsafe_set(1, -0.0)
    weights.unsafe_set(2, 0.0)
    emit_score(model, "all_zero", X, y, weights.copy())
    var two_outputs = NDArray[DType.float64](Shape(3, 2))
    for i in range(6):
        two_outputs.unsafe_set(i, 0.0)
    emit_score(model, "wrong_outputs", X, two_outputs)
    emit_score(model, "wrong_outputs_zero_weights", X, two_outputs, weights.copy())

    weights.unsafe_set(0, -1.0)
    weights.unsafe_set(2, 1.0)
    emit_score(model, "cancelling", X, y, weights.copy())

    weights.unsafe_set(1, 2.0)
    y.unsafe_set(0, -3.0)
    y.unsafe_set(1, -1.0)
    emit_score(model, "signed", X, y, weights^)

    var constant_query = NDArray[DType.float64](Shape(3, 1))
    var extremes = NDArray[DType.float64](Shape(3))
    var extreme_weights = NDArray[DType.float64](Shape(3))
    for row in range(3):
        constant_query.unsafe_set(row, 0.0)
        extremes.unsafe_set(row, Float64(row + 1) * 1e-200)
        extreme_weights.unsafe_set(row, 1e200)
    emit_score(model, "square_underflow", constant_query, extremes, extreme_weights.copy())

    extremes.unsafe_set(0, 1e200)
    extremes.unsafe_set(1, -1.0)
    extremes.unsafe_set(2, 1.0)
    extreme_weights.unsafe_set(0, 1e-200)
    extreme_weights.unsafe_set(1, 1.0)
    extreme_weights.unsafe_set(2, 1.0)
    emit_score(model, "square_overflow", constant_query, extremes, extreme_weights.copy())
    extreme_weights.unsafe_set(0, 0.0)
    emit_score(model, "zero_weight_square_overflow", constant_query, extremes, extreme_weights^)

    var query = NDArray[DType.float64](Shape(1, 1))
    var target = NDArray[DType.float64](Shape(1))
    var zero_weight = NDArray[DType.float64](Shape(1))
    query.unsafe_set(0, 0.0)
    target.unsafe_set(0, 0.0)
    zero_weight.unsafe_set(0, 0.0)
    emit_score(model, "single_zero", query, target, zero_weight^)
    emit_score(model, "single", query, target)

    query.unsafe_set(0, 1e308)
    emit_score(model, "overflow", query, target)


def check_named_score[flavor: Int](var model: _PLS[flavor]) raises:
    var X = NDArray[DType.float64](Shape(3, 1))
    var y = NDArray[DType.float64](Shape(3, 1))
    for row in range(3):
        X.unsafe_set(row, Float64(row - 1))
        y.unsafe_set(row, 4.0 * Float64(row - 1))
    var features = ColumnTable(X, ["x"])
    var target = ColumnTable(y, ["y"])
    var text = ColumnTable(NDArray[DType.float64](Shape(3, 0)), List[String]())
    text.add_strings("y", ["bad", "bad", "bad"])
    var short_text = ColumnTable(NDArray[DType.float64](Shape(2, 0)), List[String]())
    short_text.add_strings("y", ["bad", "bad"])
    try:
        var score = model.score(X, text)
        print(model.name() + "|unfitted_named_target|" + String(score))
    except error:
        print(model.name() + "|unfitted_named_target|" + String(error))
    emit_score(model, "unfitted_named_both", features, text)
    _ = model.fit(features, y)
    var renamed = ColumnTable(X, ["other"])
    emit_score(model, "renamed_features_text_target", renamed, text)
    emit_score(model, "short_text_target", features, short_text)
    var short_weights = NDArray[DType.float64](Shape(2))
    short_weights.unsafe_set(0, 1.0)
    short_weights.unsafe_set(1, 1.0)
    emit_score(model, "short_weights_text_target", features, text, short_weights^)
    emit_score(model, "text_target", features, text)
    emit_score(model, "numeric_named_target", features, target)


def check_mixed_score[y_dtype: DType, flavor: Int, x_dtype: DType](
    var model: _PLS[flavor, x_dtype],
) raises:
    var X = NDArray[x_dtype](Shape(4, 1))
    var y = NDArray[y_dtype](Shape(4, 2))
    var weights = NDArray[DType.float64](Shape(4))
    for row in range(4):
        X.unsafe_set(row, Scalar[x_dtype](row - 1))
        y.unsafe_set(2 * row, Scalar[y_dtype](0.7 * Float64(row)))
        y.unsafe_set(2 * row + 1, Scalar[y_dtype](Float64(row * row) / 3.0))
        weights.unsafe_set(row, Float64(row + 1))
    var features = ColumnTable(X.copy(), ["x"])
    _ = model.fit(X, y)
    y.unsafe_set(0, Scalar[y_dtype](0.2))
    y.unsafe_set(3, Scalar[y_dtype](-0.5))
    var targets = ColumnTable(y.copy(), ["one", "two"])

    var case_prefix = String(x_dtype) + "_"
    var prefix = model.name() + "|" + case_prefix
    emit_score(model, case_prefix + "array", X, y)
    emit_score(model, case_prefix + "tables", features, targets, weights.copy())
    print(prefix + "target_table|" + String(model.score(X, targets)))
    print(prefix + "feature_table|" + String(model.score(features, y, weights^)))

    # The logical weights occupy every second element in reverse order.
    var backing = NDArray[DType.float32](Shape(9))
    for i in range(9):
        backing.unsafe_set(i, Float64("nan").cast[DType.float32]())
    for row in range(4):
        backing.unsafe_set(7 - 2 * row, Float32(0.1 * Float64(row + 1)))
    var weights32 = backing.view_with_layout(Shape(4), NDArrayStrides(-2), 7)
    print(prefix + "array_f32_weights|" + String(model.score(X, y, weights32)))
    print(prefix + "tables_f32_weights|" + String(model.score(features, targets, sample_weight=weights32)))
    print(prefix + "target_table_f32_weights|" + String(model.score(X, targets, weights32)))
    print(prefix + "feature_table_f32_weights|" + String(model.score(features, y, weights32)))

    y.unsafe_set(0, Float64("nan").cast[y_dtype]())
    emit_score(model, case_prefix + "invalid_target", X, y)


def check_float32_weight_errors[flavor: Int](var model: _PLS[flavor]) raises:
    var X = NDArray[DType.float64](Shape(3, 1))
    var y = NDArray[DType.float64](Shape(3))
    var weights = NDArray[DType.float32](Shape(3))
    for row in range(3):
        X.unsafe_set(row, Float64(row - 1))
        y.unsafe_set(row, 4.0 * Float64(row - 1))
        weights.unsafe_set(row, Float32(row - 1))
    _ = model.fit(X, y)
    var scalar = NDArray[DType.float32](Shape())
    var short_weights = weights.view_with_layout(Shape(2), NDArrayStrides(1), 0)
    var column = weights.reshape(Shape(3, 1))
    var nonfinite = weights.copy()
    nonfinite.unsafe_set(1, Float64("inf").cast[DType.float32]())
    var zero = NDArray[DType.float32](Shape(3))
    for row in range(3):
        zero.unsafe_set(row, 0.0)
    var cases = [
        ("f32_scalar", scalar^),
        ("f32_short", short_weights^),
        ("f32_column", column^),
        ("f32_nonfinite", nonfinite^),
        ("f32_all_zero", zero^),
        ("f32_cancelling", weights^),
    ]
    for test_case in cases:
        ref name = test_case[0]
        try:
            var score = model.score(X, y, sample_weight=test_case[1])
            print(model.name() + "|" + name + "|" + String(score))
        except error:
            print(model.name() + "|" + name + "|" + String(error))


def main() raises:
    check_score(PLSRegression(n_components=1))
    check_score(PLSCanonical(n_components=1))
    check_score(CCA(n_components=1))
    check_named_score(PLSRegression(n_components=1))
    check_named_score(PLSCanonical(n_components=1))
    check_named_score(CCA(n_components=1))
    check_mixed_score[DType.float32](PLSRegression(n_components=1))
    check_mixed_score[DType.float32](PLSCanonical(n_components=1))
    check_mixed_score[DType.float32](CCA(n_components=1))
    check_mixed_score[DType.float64](PLSRegression[DType.float32](n_components=1))
    check_mixed_score[DType.float64](PLSCanonical[DType.float32](n_components=1))
    check_mixed_score[DType.float64](CCA[DType.float32](n_components=1))
    check_float32_weight_errors(PLSRegression(n_components=1))
    check_float32_weight_errors(PLSCanonical(n_components=1))
    check_float32_weight_errors(CCA(n_components=1))
