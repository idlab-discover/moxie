"""Select RidgeCV's alpha on the transformed target of a mixed-table pipeline."""
from mixed_ridge import root, square, table, vector
from moxie.base import clone
from moxie.compose import ColumnEntry, ColumnTransformer, TransformedTargetRegressor
from moxie.impute import SimpleImputer
from moxie.linear_model import RidgeCV
from moxie.pipeline import make_pipeline
from moxie.preprocessing import OneHotEncoder, StandardScaler
from parity_io import ResultLine
from std.math import nan
from std.testing import assert_equal, assert_false, assert_raises


def main() raises:
    var missing = nan[DType.float64]()
    var train = table(
        [10, missing, 30, 40, 20], [-4, 0, 7, 0, 13],
        ["red", "blue", "red", "amber", "blue"],
    )
    var test = table([35, missing, 15], [0, -4, 11], ["green", "blue", "red"], color_first=True)
    var y = vector([4, 1, 16, 25, 9])
    var numeric: List[String] = ["age", "count"]
    var categorical: List[String] = ["color"]
    var columns = ColumnTransformer(
        ColumnEntry("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric^),
        ColumnEntry("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), categorical^),
    )
    var pipe = make_pipeline(columns^.as_table_transformer(), RidgeCV(store_cv_results=True))
    var model = TransformedTargetRegressor[DType.float64, type_of(pipe)](
        pipe^, func=root, inverse_func=square,
    )
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(test)

    _ = model.fit(train, y)
    ref fitted = model.regressor_.value()
    assert_equal(fitted.n_features_in_(), 3)
    ref ridge = fitted.estimator
    var result = ResultLine("mixed_ridge_cv")
    result.scalar("alpha", ridge.alpha_[Float64])
    result.scalar("best_score", ridge.best_score_[Float64])
    result.add("cv_results", ridge.cv_results_.value())
    result.add("predict", model.predict(test))
    result.scalar("score", model.score(test, vector([16, 4, 9])))

    with assert_raises():
        _ = model.fit(train, vector([1, 4]))
    result.add("after_failed_refit", model.predict(test))

    var fresh = clone(model)
    assert_false(fresh.__sklearn_is_fitted__())
    var params = fresh.get_params()
    var regressor = params.regressor.value().copy()
    var pipeline_params = regressor.get_params()
    pipeline_params.estimator.alphas = Float64(100)
    _ = regressor.set_params(pipeline_params)
    _ = fresh.set_params(regressor=regressor^)
    _ = fresh.fit(train, y)
    result.add("changed_candidates", fresh.predict(test))
    _ = model.fit(train, y * 4.0)
    result.add("refit", model.predict(test))
    result.emit()
