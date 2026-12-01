"""Compare a predictive pipeline on mixed tables against pinned scikit-learn."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn.preprocessing
from sklearn import config_context
from sklearn.base import clone
from sklearn.exceptions import UnsetMetadataPassedError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "columns"))
from mixed_parity import ROOT, compose, data, encoders, impute, io, pipeline


def check_ridge_cv(regressor, ridge, ridge_source, train, test, y):
    for method in (ridge.RidgeCV.fit, ridge._BaseRidgeCV.fit, ridge._RidgeGCV.fit):
        io.pinned_code(method, ridge_source)
    model = clone(regressor).set_params(regressor__ridge=ridge.RidgeCV(store_cv_results=True))
    model.fit(train, y)
    estimator = model.regressor_.named_steps["ridge"]
    prediction = model.predict(test)
    with np.testing.assert_raises(ValueError):
        clone(model).fit(train, y[:2])
    changed = clone(model).set_params(regressor__ridge__alphas=[100.0]).fit(train, y)
    assert estimator.alpha_ != 100.0
    expected = {
        "alpha": estimator.alpha_,
        "best_score": estimator.best_score_,
        "cv_results": estimator.cv_results_,
        "predict": prediction,
        "score": model.score(test, np.array([16, 4, 9])),
        # Native fit commits only after the entire pipeline succeeds.
        "after_failed_refit": prediction,
        "changed_candidates": changed.predict(test),
        "refit": model.fit(train, 4 * y).predict(test),
    }
    binary = ROOT / "builds/tests/compose/pipeline/mixed_ridge_cv"
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)["mixed_ridge_cv"]
    assert set(actual) == set(expected)
    np.testing.assert_array_equal(actual["alpha"], expected["alpha"])
    np.testing.assert_array_equal(actual["after_failed_refit"], actual["predict"])
    # Spectral factorization and inverse target transformation can round differently.
    errors = {key: io.close(actual[key], value, 1e-12, 1e-12, key) for key, value in expected.items()}
    print(f"mixed transformed-target RidgeCV: {len(errors)} outputs, "
          f"alpha exact ({actual['alpha']}), max numeric error {max(errors.values()):.3g}")


def main():
    ridge_base = "sklearn/linear_model/_base.py"
    ridge_source = "sklearn/linear_model/_ridge.py"
    target_source = "sklearn/compose/_target.py"
    function_source = "sklearn/preprocessing/_function_transformer.py"
    isotonic_source = "sklearn/isotonic.py"
    io.verify_reference([ridge_base, ridge_source, target_source, function_source, isotonic_source])
    io.load_pinned(ridge_base, register=True)
    ridge = io.load_pinned(ridge_source)
    function = io.load_pinned(function_source)
    sklearn.preprocessing.FunctionTransformer = function.FunctionTransformer
    target = io.load_pinned(target_source)
    isotonic = io.load_pinned(isotonic_source)
    io.pinned_code(ridge.Ridge.fit, ridge_source)
    io.pinned_code(target.TransformedTargetRegressor.fit, target_source)
    io.pinned_code(target.TransformedTargetRegressor.predict, target_source)
    io.pinned_code(target.FunctionTransformer.fit, function_source)
    io.pinned_code(isotonic.IsotonicRegression.fit, isotonic_source)

    train = pd.DataFrame({
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "count": np.array([-4, 0, 7, 0, 13], dtype=np.int64),
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", "blue", "red"]),
        "age": [35.0, np.nan, 15.0],
        "count": np.array([0, -4, 11], dtype=np.int64),
    })
    y = np.array([2, -1, 5, 7, 0], dtype=np.float64)
    with config_context(enable_metadata_routing=True):
        scaler = data.StandardScaler().set_fit_request(sample_weight="scale_weight")
    columns = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), scaler), ["age", "count"]),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
    ])
    model = pipeline.make_pipeline(columns, ridge.Ridge()).fit(train, y)
    assert model.n_features_in_ == 3
    prediction = model.predict(test)
    transformed = columns.transform(test)
    expected = {
        "transform": transformed,
        "predict": prediction,
        "score": model.score(test, np.array([5, 0, 2])),
        # Native ColumnTransformer preserves its fitted state on a schema error.
        "after_failed_refit": prediction,
        "changed_alpha": clone(model).set_params(
            ridge__alpha=3.0,
        ).fit(train, y).predict(test),
        "original": prediction,
        "refit": model.fit(train, 2 * y).predict(test),
        "adapted_transform": transformed,
        "adapted_fit": transformed,
    }
    regressor = target.TransformedTargetRegressor(
        regressor=model, func=np.sqrt, inverse_func=np.square,
    )
    positive_y = np.array([4, 1, 16, 25, 9], dtype=np.float64)
    weights = np.array([1, 4, 2, 5, 1], dtype=np.float64)
    direct = target.TransformedTargetRegressor(
        regressor=isotonic.IsotonicRegression(), func=np.sqrt, inverse_func=np.square,
    )
    distance = pd.DataFrame({"distance": [0.0, 1.0, 2.0, 3.0]})
    direct_y = np.array([1, 9, 4, 16], dtype=np.float64)
    direct_weights = np.array([1, 4, 1, 1], dtype=np.float64)
    with config_context(enable_metadata_routing=True):
        with np.testing.assert_raises(TypeError):
            clone(regressor).fit(train, positive_y, other=weights)
        with np.testing.assert_raises(ValueError):
            clone(regressor).fit(train, positive_y, scale_weight=weights[:2])
        weighted = regressor.fit(train, positive_y, scale_weight=weights).predict(test)
        unweighted = regressor.fit(train, positive_y).predict(test)
        assert not np.allclose(weighted, unweighted)
        with np.testing.assert_raises(UnsetMetadataPassedError):
            clone(direct).fit(distance, direct_y, sample_weight=direct_weights)
        direct.regressor.set_fit_request(sample_weight="isotonic_weight")
        direct_weighted = direct.fit(distance, direct_y, isotonic_weight=direct_weights).predict(distance)
    expected.update({
        "target_n_features_in": regressor.n_features_in_,
        "target_routed": weighted,
        "target_after_failed_refit": weighted,
        "target_from_parent": weighted,
        "target_empty_metadata": unweighted,
        "target_direct_weight": direct_weighted,
        "target_explicit_weight": direct.fit(distance, direct_y, sample_weight=direct_weights).predict(distance),
    })
    binary = ROOT / "builds/tests/compose/pipeline/mixed_ridge"
    output = io.run(ROOT, binary, capture=True).stdout
    actual = io.parse_results(output)["mixed_ridge"]
    assert set(actual) == set(expected)
    assert actual["target_n_features_in"] == expected["target_n_features_in"]
    target_names = [line.split("|")[1] for line in output.splitlines()
                    if line.startswith("target_input_name|")]
    assert target_names == regressor.feature_names_in_.tolist()
    for key in ("transform", "adapted_transform", "adapted_fit"):
        np.testing.assert_array_equal(actual[key][:, 2:], transformed[:, 2:])
    names = [line.split("|")[1] for line in output.splitlines() if line.startswith("name|")]
    spans = {
        name: slice(int(start), int(stop))
        for _, name, start, stop in (
            line.split("|") for line in output.splitlines() if line.startswith("span|")
        )
    }
    assert names == columns.get_feature_names_out().tolist()
    assert spans == columns.output_indices_
    # Float64 reductions and the Cholesky solve can round differently.
    errors = {key: io.close(actual[key], value, 1e-12, 1e-12, key) for key, value in expected.items()}
    print(f"mixed Ridge pipeline and routed targets: {len(errors)} outputs, "
          f"one-hot values, names and spans exact, max numeric error {max(errors.values()):.3g}")
    check_ridge_cv(regressor, ridge, ridge_source, train, test, positive_y)


if __name__ == "__main__":
    main()
