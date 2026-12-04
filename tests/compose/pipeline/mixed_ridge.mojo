"""Use a mixed ColumnTable as the input of a native predictive pipeline."""
from moxie.base import clone
from moxie.utils._categorical import categorical_column
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer, TransformedTargetRegressor
from moxie.impute import SimpleImputer
from moxie.isotonic import IsotonicRegression
from moxie.linear_model import Ridge
from moxie.metadata_routing import FitWeightRouter
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.math import nan, sqrt
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def vector(values: List[Float64]) raises -> NDArray[DType.float64]:
    var result = zeros[DType.float64](Shape(len(values)))
    for i in range(len(values)):
        result.unsafe_set(i, values[i])
    return result^


def table(
    ages: List[Float64], counts: List[Int64], colors: List[Optional[String]], color_first: Bool = False,
) raises -> ColumnTable[]:
    var result = ColumnTable(vector(ages).reshape(Shape(len(ages), 1)), ["age"])
    var count = zeros[DType.int64](Shape(len(counts)))
    for i in range(len(counts)):
        count.unsafe_set(i, counts[i])
    result.add_numeric("count", count)
    result.add_categorical("color", categorical_column(colors), position=0 if color_first else 2)
    return result^


def root(y: NDArray[DType.float64]) raises -> NDArray[DType.float64]:
    var result = y.copy()
    for i in range(y.size):
        result.unsafe_set(i, sqrt(y.unsafe_get(i)))
    return result^


def square(y: NDArray[DType.float64]) raises -> NDArray[DType.float64]:
    return y * y


def fit_from_parent[R: FitWeightRouter](
    mut model: R, X: R.Input, y: R.Target, metadata: Dict[String, R.FitMetadataWeight],
) raises:
    model.fit_with_routed_weights(X, y, metadata)


def check_direct_target_weights(mut result: ResultLine) raises:
    var X = ColumnTable(vector([0, 1, 2, 3]).reshape(Shape(4, 1)), ["distance"])
    var y = vector([1, 9, 4, 16])
    var weights = vector([1, 4, 1, 1])
    var isotonic = IsotonicRegression()
    var model = TransformedTargetRegressor(isotonic.copy(), func=root, inverse_func=square)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = model.fit(X, y, metadata={"sample_weight": weights.copy()})
    assert_false(model.__sklearn_is_fitted__())

    _ = isotonic.set_fit_request(sample_weight="isotonic_weight")
    _ = model.set_params(regressor=isotonic^)
    _ = model.fit(X, y, metadata={"isotonic_weight": weights.copy()})
    assert_equal(model.feature_names_in_.value(), ["distance"])
    result.add("target_direct_weight", model.predict(X))
    _ = model.fit(X, y, sample_weight=weights)
    result.add("target_explicit_weight", model.predict(X))


def main() raises:
    var missing = nan[DType.float64]()
    var train = table([10, missing, 30, 40, 20], [-4, 0, 7, 0, 13], ["red", "blue", "red", "amber", "blue"])
    var test = table([35, missing, 15], [0, -4, 11], ["green", "blue", "red"], color_first=True)
    var y = vector([2, -1, 5, 7, 0])
    var numeric: List[String] = ["age", "count"]
    var categorical: List[String] = ["color"]
    var scaler = StandardScaler()
    _ = scaler.set_fit_request(sample_weight="scale_weight")
    var columns = ColumnTransformer(
        ColumnEntry("num", make_pipeline(SimpleImputer(strategy="median"), scaler^), numeric^),
        ColumnEntry("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), categorical^),
    )
    var pipe = make_pipeline(columns^.as_table_transformer(), Ridge())
    assert_equal(pipe.transformer_name, "columntransformer")
    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(test)

    _ = pipe.fit(train, y)
    assert_equal(pipe.n_features_in_(), 3)
    var result = ResultLine("mixed_ridge")
    result.add("transform", pipe.transformer.transform(test))
    result.add("predict", pipe.predict(test))
    result.scalar("score", pipe.score(test, vector([5, 0, 2])))
    for name in pipe.transformer.get_feature_names_out():
        print(t"name|{name}")
    ref spans = pipe.transformer.columns.output_indices_.value()
    for name in ["num", "cat", "remainder"]:
        ref span = spans[name]
        print(t"span|{name}|{span.start}|{span.stop}")

    var invalid = ColumnTable(zeros[DType.float64](Shape(3, 1)), ["age"])
    with assert_raises(contains="columns are missing from the named input"):
        _ = pipe.predict(invalid)
    with assert_raises(contains="is not a column of the dataframe"):
        _ = pipe.fit(invalid, vector([0, 0, 0]))
    result.add("after_failed_refit", pipe.predict(test))

    var fresh = clone(pipe)
    assert_false(fresh.transformer.__sklearn_is_fitted__())
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    params.estimator.alpha = Float64(3)
    _ = fresh.set_params(params)
    _ = fresh.fit(train, y)
    result.add("changed_alpha", fresh.predict(test))
    result.add("original", pipe.predict(test))
    _ = pipe.fit(train, vector([4, -2, 10, 14, 0]))
    result.add("refit", pipe.predict(test))

    var fitted_columns = pipe.transformer.columns.copy()
    var adapted = fitted_columns^.as_table_transformer()
    assert_true(adapted.__sklearn_is_fitted__())
    result.add("adapted_transform", adapted.transform(test))
    var standalone = clone(adapted)
    _ = standalone.fit(train)
    result.add("adapted_fit", standalone.transform(test))

    var target = TransformedTargetRegressor[DType.float64, type_of(pipe)](
        clone(pipe), func=root, inverse_func=square,
    )
    var positive_y = vector([4, 1, 16, 25, 9])
    var weights = vector([1, 4, 2, 5, 1])
    with assert_raises(contains="NotFittedError"):
        _ = target.get_n_features_in()
    with assert_raises(contains="unexpected metadata keys"):
        _ = target.fit(train, positive_y, metadata={"other": weights.copy()})
    assert_false(target.__sklearn_is_fitted__())
    _ = target.fit(train, positive_y, metadata={"scale_weight": weights.copy()})
    result.integer("target_n_features_in", target.get_n_features_in())
    for name in target.feature_names_in_.value():
        print(String("target_input_name|", name))
    result.add("target_routed", target.predict(test))
    with assert_raises(contains="sample_weight.shape"):
        _ = target.fit(train, positive_y, metadata={"scale_weight": vector([1, 2])})
    result.add("target_after_failed_refit", target.predict(test))
    assert_equal(target.n_features_in_.value(), 3)
    assert_equal(target.feature_names_in_.value(), ["age", "count", "color"])

    var fresh_target = clone(target)
    assert_false(fresh_target.__sklearn_is_fitted__())
    assert_false(Bool(fresh_target.feature_names_in_))
    fit_from_parent(
        fresh_target, train, positive_y, {"scale_weight": weights.copy(), "outer_weight": weights.copy()},
    )
    result.add("target_from_parent", fresh_target.predict(test))
    assert_equal(fresh_target.n_features_in_.value(), 3)
    _ = target.fit(train, positive_y, metadata={})
    result.add("target_empty_metadata", target.predict(test))
    _ = target.fit(test, vector([9, 4, 16]))
    assert_equal(target.feature_names_in_.value(), ["color", "age", "count"])
    check_direct_target_weights(result)
    result.emit()
