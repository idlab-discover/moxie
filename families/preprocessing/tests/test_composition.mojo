"""Preprocessing estimators inside Moxie compositions.

Pipelines, nested pipelines, ColumnTransformer and clone must give exactly
what the same steps give when called by hand, as in sklearn. The dense
StandardScaler–Ridge cross-validation and search regression is in
tests/compose/pipeline/scaled_ridge_search.mojo.
"""
from numojo import NDArray, Shape, Item, zeros
from std.testing import assert_equal, assert_true, assert_false
from moxie.base import clone
from moxie._feature_metadata import InputFeatureCount
from moxie.compose import ColumnTransformer, ColumnEntry, ColumnTable
from moxie.linear_model import Ridge
from moxie.pipeline import Pipeline, make_pipeline
from moxie.preprocessing import (
    StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, PolynomialFeatures, FunctionTransformer,
    QuantileTransformer, PowerTransformer, SplineTransformer, KBinsDiscretizer,
)

comptime Dense = NDArray[DType.float64]


def data(rows: Int, cols: Int, shift: Float64 = 0) raises -> Dense:
    var X = zeros[DType.float64](Shape(rows, cols))
    for i in range(rows):
        for j in range(cols):
            var k = Float64(i * cols + j)
            X.unsafe_set(i * cols + j, shift + Float64((i * 7 + j * 3) % 11) + 0.1 * k + Float64(j * j))
    return X^


def target(X: Dense) raises -> Dense:
    var y = zeros[DType.float64](Shape(X.shape[0]))
    for i in range(X.shape[0]):
        y.unsafe_set(i, 2.0 * X.item(i, 0) - X.item(i, 1) + 0.5 * Float64(i % 3))
    return y^


def assert_same(a: Dense, b: Dense, what: String) raises:
    assert_equal(a.size, b.size, what + ": size")
    for k in range(a.size):
        assert_equal(a.unsafe_get(k), b.unsafe_get(k), what + ": element " + String(k))


def test_pipeline() raises:
    var X = data(30, 3)
    var y = target(X)
    var X_new = data(7, 3, 4.0)
    var pipe = Pipeline(StandardScaler(), Ridge(alpha=0.5), transformer_name="scale", estimator_name="ridge")
    _ = pipe.transformer.set_output(transform="table")
    assert_false(pipe.__sklearn_is_fitted__())
    var predicted = pipe.fit(X, y).predict(X_new)
    var scaler = StandardScaler()
    var model = Ridge(alpha=0.5)
    _ = model.fit(scaler.fit_transform(X), y)
    assert_same(predicted, model.predict(scaler.transform(X_new)), "Pipeline(StandardScaler, Ridge)")
    assert_same(pipe.transformer.mean_.value(), scaler.mean_.value(), "fitted scaler inside the pipeline")
    # Clone is unfitted with the same configuration; refitting the clone reproduces the result.
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    assert_same(fresh.fit(X, y).predict(X_new), predicted, "refit clone")
    assert_true(fresh.transformer.transform_output(X_new).isa[ColumnTable[DType.float64]]())
    # set_params on the nested scaler record, then refit: with_mean=False changes the scaling.
    var params = pipe.get_params()
    params.transformer.with_mean = False
    _ = pipe.set_params(params).fit(X, y)
    assert_false(pipe.transformer.with_mean)
    var plain = StandardScaler(with_mean=False)
    var refit = Ridge(alpha=0.5)
    _ = refit.fit(plain.fit_transform(X), y)
    assert_same(pipe.predict(X_new), refit.predict(plain.transform(X_new)), "set_params then refit")


def raises_before_fit[T: InputFeatureCount](model: T) raises:
    var raised = False
    try:
        _ = model.get_n_features_in()
    except e:
        raised = String(e).startswith("AttributeError:")
    assert_true(raised, "n_features_in_ must be absent before fit")


def test_n_features_in() raises:
    # sklearn: Pipeline.n_features_in_ is the first step's attribute, which every
    # scaler sets in fit and lacks before fit (AttributeError).
    var X = data(12, 4)
    var y = target(X)
    raises_before_fit(StandardScaler())
    raises_before_fit(MinMaxScaler())
    raises_before_fit(MaxAbsScaler())
    raises_before_fit(RobustScaler())
    var standard = StandardScaler()
    var minmax = MinMaxScaler()
    var maxabs = MaxAbsScaler()
    var robust = RobustScaler()
    _ = standard.fit(X)
    _ = minmax.fit(X)
    _ = maxabs.fit(X)
    _ = robust.fit(X)
    assert_equal(standard.get_n_features_in(), 4)
    assert_equal(minmax.get_n_features_in(), 4)
    assert_equal(maxabs.get_n_features_in(), 4)
    assert_equal(robust.get_n_features_in(), 4)
    var pipe = Pipeline(StandardScaler(), Ridge(), transformer_name="scale", estimator_name="ridge")
    var unfitted = False
    try:
        _ = pipe.n_features_in_()
    except e:
        unfitted = String(e).startswith("AttributeError:")
    assert_true(unfitted, "Pipeline.n_features_in_ before fit")
    _ = pipe.fit(X, y)
    assert_equal(pipe.n_features_in_(), 4)
    # Refit on a different width replaces the learned count.
    var wider = data(12, 6)
    _ = pipe.fit(wider, y)
    assert_equal(pipe.n_features_in_(), 6)
    var nested = Pipeline(
        RobustScaler(), Pipeline(MinMaxScaler(), Ridge(), transformer_name="minmax", estimator_name="ridge"),
        transformer_name="robust", estimator_name="inner",
    )
    _ = nested.fit(X, y)
    assert_equal(nested.n_features_in_(), 4)


def test_nested_pipelines() raises:
    var X = data(25, 2)
    var y = target(X)
    var tail = Pipeline(StandardScaler(), Ridge(alpha=1.0))
    var pipe = Pipeline(PolynomialFeatures(2), tail^)
    var predicted = pipe.fit(X, y).predict(X)
    var poly = PolynomialFeatures(2)
    var scaler = StandardScaler()
    var model = Ridge(alpha=1.0)
    _ = model.fit(scaler.fit_transform(poly.fit_transform(X)), y)
    assert_same(predicted, model.predict(scaler.transform(poly.transform(X))), "Pipeline(PolynomialFeatures, Pipeline(StandardScaler, Ridge))")
    # Every Float64 NDArray transformer slots into the same position.
    var spline = Pipeline(SplineTransformer(n_knots=4, degree=2), Ridge(alpha=1e-3))
    var direct = SplineTransformer(n_knots=4, degree=2)
    var ridge = Ridge(alpha=1e-3)
    _ = ridge.fit(direct.fit_transform(X), y)
    assert_same(spline.fit(X, y).predict(X), ridge.predict(direct.transform(X)), "Pipeline(SplineTransformer, Ridge)")
    var power = Pipeline(PowerTransformer(), Ridge(alpha=1.0))
    var pt = PowerTransformer()
    var ridge2 = Ridge(alpha=1.0)
    _ = ridge2.fit(pt.fit_transform(X), y)
    assert_same(power.fit(X, y).predict(X), ridge2.predict(pt.transform(X)), "Pipeline(PowerTransformer, Ridge)")
    var quantile = Pipeline(QuantileTransformer(n_quantiles=10), Ridge(alpha=1.0))
    var qt = QuantileTransformer(n_quantiles=10)
    var ridge3 = Ridge(alpha=1.0)
    _ = ridge3.fit(qt.fit_transform(X), y)
    assert_same(quantile.fit(X, y).predict(X), ridge3.predict(qt.transform(X)), "Pipeline(QuantileTransformer, Ridge)")
    var bins = Pipeline(KBinsDiscretizer(3, encode="onehot-dense", strategy="uniform"), Ridge(alpha=1.0))
    var kb = KBinsDiscretizer(3, encode="onehot-dense", strategy="uniform")
    var ridge4 = Ridge(alpha=1.0)
    _ = ridge4.fit(kb.fit_transform(X), y)
    assert_same(bins.fit(X, y).predict(X), ridge4.predict(kb.transform(X)), "Pipeline(KBinsDiscretizer, Ridge)")


def test_column_transformer() raises:
    # ColumnTransformer copies its components, so they must be Copyable.
    var X = data(12, 4)
    var X_new = data(5, 4, 3.0)
    var ct = ColumnTransformer(
        ColumnEntry("poly", PolynomialFeatures(2, include_bias=False), [0, 1]),
        ColumnEntry("bins", KBinsDiscretizer(3, encode="ordinal", strategy="uniform"), [3]),
        remainder="passthrough",
    )
    var labeled = ct.fit_transform_table(X)
    ref Z = labeled.values()
    assert_equal(Z.shape[0], 12)
    assert_equal(Z.shape[1], 7)
    var poly = PolynomialFeatures(2, include_bias=False)
    var bins = KBinsDiscretizer(3, encode="ordinal", strategy="uniform")
    var left = poly.fit_transform(_columns(X, [0, 1]))
    var right = bins.fit_transform(_columns(X, [3]))
    for i in range(12):
        for j in range(5):
            assert_equal(Z.item(i, j), left.item(i, j))
        assert_equal(Z.item(i, 5), right.item(i, 0))
        assert_equal(Z.item(i, 6), X.item(i, 2))
    var names = ct.get_feature_names_out()
    assert_equal(labeled.schema().names, names)
    assert_equal(names[0], "poly__x0")
    assert_equal(names[4], "poly__x1^2")
    assert_equal(names[5], "bins__x3")
    assert_equal(names[6], "remainder__x2")
    var T = ct.transform(X_new)
    var expected_left = poly.transform(_columns(X_new, [0, 1]))
    for i in range(5):
        assert_equal(T.item(i, 3), expected_left.item(i, 3))
        assert_equal(T.item(i, 5), bins.transform(_columns(X_new, [3])).item(i, 0))
    var spline = ColumnTransformer(
        ColumnEntry("spline", SplineTransformer(n_knots=4, degree=2), [1, 2]),
        ColumnEntry("same", FunctionTransformer(feature_names_out="one-to-one"), [0]),
    )
    _ = spline.fit(X)
    var spline_table = spline.transform_table(X_new)
    assert_equal(spline_table.schema().names[0], "spline__x1_sp_0")
    ref S = spline_table.values()
    var direct = SplineTransformer(n_knots=4, degree=2)
    _ = direct.fit(_columns(X, [1, 2]))
    var D = direct.transform(_columns(X_new, [1, 2]))
    assert_equal(S.shape[1], D.shape[1] + 1)
    for i in range(5):
        for j in range(D.shape[1]):
            assert_equal(S.item(i, j), D.item(i, j))
        assert_equal(S.item(i, D.shape[1]), X_new.item(i, 0))
    assert_false(clone(spline).__sklearn_is_fitted__())
    # The scalers are Copyable once their `copy` field is named `copy_input`.
    var scaled = ColumnTransformer(
        ColumnEntry("std", StandardScaler(), [0, 1]),
        ColumnEntry("mm", MinMaxScaler(), [3]),
        ColumnEntry("rob", RobustScaler(), [2]),
    )
    var W = scaled.fit(X).transform(X_new)
    var std = StandardScaler()
    var mm = MinMaxScaler()
    var rob = RobustScaler()
    _ = std.fit(_columns(X, [0, 1]))
    _ = mm.fit(_columns(X, [3]))
    _ = rob.fit(_columns(X, [2]))
    var a = std.transform(_columns(X_new, [0, 1]))
    var b = mm.transform(_columns(X_new, [3]))
    var c = rob.transform(_columns(X_new, [2]))
    for i in range(5):
        assert_equal(W.item(i, 0), a.item(i, 0))
        assert_equal(W.item(i, 1), a.item(i, 1))
        assert_equal(W.item(i, 2), b.item(i, 0))
        assert_equal(W.item(i, 3), c.item(i, 0))
    var scaled_names = scaled.get_feature_names_out()
    assert_equal(scaled_names[0], "std__x0")
    assert_equal(scaled_names[3], "rob__x2")
    assert_true(StandardScaler(copy=False).get_params().copy_input == False)


def test_function_output_pipeline() raises:
    comptime Table = ColumnTable[DType.float64]
    var X = data(4, 2)
    var query = data(2, 2, shift=1.0)
    var pipe = make_pipeline(
        StandardScaler(), FunctionTransformer(feature_names_out="one-to-one"),
    )
    var training = pipe.set_output(transform="table").fit_transform_output(X)
    assert_equal(training[Table].schema().names, ["x0", "x1"])
    assert_same(training[Table].values(), pipe.transform(X), "Pipeline training table")
    var inference = pipe.transform_output(query)
    assert_same(inference[Table].values(), pipe.transform(query), "Pipeline inference table")
    var plain = pipe.set_output(transform="default").transform_output(query)
    assert_same(plain[Dense], inference[Table].values(), "Pipeline default output")


def _columns(X: Dense, columns: List[Int]) raises -> Dense:
    var out = zeros[DType.float64](Shape(X.shape[0], len(columns)))
    for i in range(X.shape[0]):
        for j in range(len(columns)):
            out.unsafe_set(i * len(columns) + j, X.item(i, columns[j]))
    return out^


def main() raises:
    test_pipeline()
    test_n_features_in()
    test_nested_pipelines()
    test_column_transformer()
    test_function_output_pipeline()
    print("PASS preprocessing composition: pipelines, nested pipelines, ColumnTransformer, clone")
