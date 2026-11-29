"""Compare Pipeline fit metadata and isotonic output with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from sklearn import clone, config_context
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.utils.metadata_routing import MetadataRouter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests/isotonic")]
import compose_parity_io as io
from check_parity import load_reference


def check_nested(X, y, scale_weights, model_weights, Pipeline, StandardScaler, IsotonicRegression):
    outer = StandardScaler().set_fit_request(sample_weight=True)
    inner = StandardScaler().set_fit_request(sample_weight=True)
    model = IsotonicRegression()
    tail = Pipeline([("inner", inner), ("model", model)])
    nested = Pipeline([("outer", outer), ("tail", tail)])
    with np.testing.assert_raises(TypeError):
        nested.fit(X, y, sample_weight=model_weights, typo=scale_weights)
    with np.testing.assert_raises(UnsetMetadataPassedError):
        nested.fit(X, y, sample_weight=model_weights)

    with np.testing.assert_raises(TypeError):
        nested.fit_transform(X, y, sample_weight=model_weights, typo=scale_weights)
    with np.testing.assert_raises(UnsetMetadataPassedError):
        nested.fit_transform(X, y, sample_weight=model_weights)

    model.set_fit_request(sample_weight=True)
    expected = {
        "nested_shared_training": nested.fit_transform(X, y, sample_weight=model_weights),
        "nested_shared": nested.fit(X, y, sample_weight=model_weights).predict(X),
        "nested_shared_outer_mean": outer.mean_.copy(),
        "nested_shared_inner_mean": inner.mean_.copy(),
    }

    outer.set_fit_request(sample_weight="outer_weights")
    inner.set_fit_request(sample_weight="inner_weights")
    inner_weights = model_weights.copy()
    inner_weights[0] = 4
    fresh = clone(nested)
    separate = dict(outer_weights=scale_weights, inner_weights=inner_weights,
                    sample_weight=model_weights)
    fresh.set_output(transform="pandas")
    labeled = fresh.fit_transform(X, y, **separate)
    assert labeled.columns.tolist() == ["isotonicregression0"]
    assert labeled.dtypes.iloc[0] == X.dtype
    np.testing.assert_array_equal(labeled.index, np.arange(len(X)))
    expected["nested_separate_labeled_training"] = labeled.to_numpy()
    expected["nested_separate_selected_training"] = labeled.to_numpy()
    expected["nested_selected_outer_mean"] = fresh["outer"].mean_.copy()
    expected["nested_selected_inner_mean"] = fresh["tail"]["inner"].mean_.copy()
    fresh.set_output(transform="default")
    expected["nested_separate_training"] = fresh.fit_transform(X, y, **separate)
    fresh.fit(X, y, **separate)
    expected["nested_separate"] = fresh.predict(X)
    expected["nested_separate_outer_mean"] = fresh["outer"].mean_.copy()
    expected["nested_separate_inner_mean"] = fresh["tail"]["inner"].mean_.copy()
    expected["nested_empty_training"] = fresh.fit_transform(X, y)
    expected["nested_empty"] = fresh.fit(X, y).predict(X)

    inner_only = Pipeline([("identity", "passthrough"), ("tail", tail)])
    inner.set_fit_request(sample_weight=True)
    model.set_fit_request(sample_weight=False)
    expected["nested_inner_only_training"] = inner_only.fit_transform(X, y, sample_weight=model_weights)
    expected["nested_inner_only"] = inner_only.fit(X, y, sample_weight=model_weights).predict(X)
    expected["nested_inner_only_mean"] = inner.mean_.copy()
    return expected


def check_selected_output(X, y, Pipeline, StandardScaler, IsotonicRegression):
    def values(table, rows):
        assert table.columns.tolist() == ["isotonicregression0"]
        assert table.dtypes.iloc[0] == X.dtype
        np.testing.assert_array_equal(table.index, np.arange(rows))
        return table.to_numpy()

    query = np.array([[2.5], [0.5], [1.5]], dtype=X.dtype)
    flat = Pipeline([("outer", StandardScaler()), ("model", IsotonicRegression())])
    expected = {"output_default_training": flat.fit_transform(X, y)}
    expected["output_flat_table"] = values(
        flat.set_output(transform="pandas").transform(query), len(query)
    )
    tail = Pipeline([("inner", StandardScaler()), ("model", IsotonicRegression())])
    nested = Pipeline([("outer", StandardScaler()), ("tail", tail)])
    fresh = clone(nested.set_output(transform="pandas"))
    expected["output_nested_table_training"] = values(fresh.fit_transform(X, y), len(X))
    expected["output_nested_table"] = values(
        fresh.set_output(transform=None).transform(query), len(query)
    )
    expected["output_nested_reset"] = fresh.set_output(transform="default").transform(query)
    return expected


def check_isotonic_prefix(X, y, prefix_weights, final_weights, Pipeline, IsotonicRegression):
    prefix = IsotonicRegression()
    terminal = IsotonicRegression().set_fit_request(sample_weight=True)
    pipe = Pipeline([("prefix", prefix), ("terminal", terminal)])
    with np.testing.assert_raises(UnsetMetadataPassedError):
        pipe.fit(X, y, sample_weight=final_weights)

    prefix.set_fit_request(sample_weight="prefix_weights")
    prefix.set_score_request(sample_weight="unused_score_weights")
    metadata = dict(prefix_weights=prefix_weights, sample_weight=final_weights)
    with np.testing.assert_raises(TypeError):
        pipe.fit(X, y, **metadata, unused_score_weights=prefix_weights)
    expected = {
        "isotonic_prefix_predict": pipe.fit(X, y, **metadata).predict(X),
        "isotonic_prefix_training": prefix.transform(X),
        "isotonic_prefix_fit_transform": pipe.fit_transform(X, y, **metadata),
    }
    expected["isotonic_prefix_fit_transform_output"] = expected["isotonic_prefix_fit_transform"]
    terminal.set_output(transform="pandas")
    table = pipe.fit_transform(X, y, **metadata)
    assert table.columns.tolist() == ["isotonicregression0"]
    assert table.dtypes.iloc[0] == X.dtype
    expected["isotonic_prefix_fit_transform_table"] = table.to_numpy()

    prefix.set_fit_request(sample_weight=False)
    pipe.fit(X, y, sample_weight=final_weights)
    expected["isotonic_prefix_declined"] = prefix.transform(X)
    return expected


def main():
    pipeline_source = "sklearn/pipeline.py"
    scaler_source = "sklearn/preprocessing/_data.py"
    routing_source = "sklearn/utils/_metadata_requests.py"
    output_source = "sklearn/utils/_set_output.py"
    io.verify_reference([pipeline_source, scaler_source, routing_source, output_source])
    assert Path(getfile(MetadataRouter)).read_bytes() == (io.REFERENCE / routing_source).read_bytes()
    Pipeline = io.load_pinned(pipeline_source).Pipeline
    StandardScaler = io.load_pinned(scaler_source).StandardScaler
    reference = load_reference(io.REFERENCE)
    sys.modules[reference.__name__] = reference
    IsotonicRegression = reference.IsotonicRegression
    io.pinned_code(Pipeline.fit_transform, pipeline_source)
    io.pinned_code(Pipeline.set_output, pipeline_source)
    io.pinned_code(Pipeline.transform, pipeline_source)
    io.pinned_code(StandardScaler.fit, scaler_source)
    pinned_output = io.load_pinned(output_source)

    binary = ROOT / "builds/tests/pipeline/test_pipeline_fit_metadata"
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert set(actual) == {"float32", "float64"}
    for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-12)):
        X = np.arange(4, dtype=dtype).reshape(-1, 1)
        y = np.array([0, 4, 2, 8], dtype=dtype)
        scale_weights = np.array([1, 1, 1, 5], dtype=dtype)
        model_weights = np.array([1, 1, 3, 1], dtype=dtype)
        scale = StandardScaler()
        model = IsotonicRegression()
        pipe = Pipeline([("scale", scale), ("model", model)])
        expected = {}
        with config_context(enable_metadata_routing=True):
            scale.set_fit_request(sample_weight=True)
            with np.testing.assert_raises(UnsetMetadataPassedError):
                pipe.fit(X, y, sample_weight=model_weights)
            with np.testing.assert_raises(UnsetMetadataPassedError):
                pipe.fit_transform(X, y, sample_weight=model_weights)
            scale.set_fit_request(sample_weight="scale_weights")
            model.set_fit_request(sample_weight="model_weights")
            separate = {"scale_weights": scale_weights, "model_weights": model_weights}
            with np.testing.assert_raises(TypeError):
                pipe.fit(X, y, **separate, typo=scale_weights)
            with np.testing.assert_raises(TypeError):
                pipe.fit_transform(X, y, **separate, typo=scale_weights)
            expected["separate_training"] = pipe.fit_transform(X, y, **separate)
            expected["separate_training_mean"] = scale.mean_.copy()
            expected["separate_selected_training"] = expected["separate_training"]
            expected["empty_selected_training"] = pipe.fit_transform(X, y)
            pipe.set_output(transform="pandas")
            labeled = pipe.fit_transform(X, y, **separate)
            assert labeled.shape == (len(X), 1)
            assert labeled.columns.tolist() == ["isotonicregression0"]
            assert labeled.dtypes.iloc[0] == dtype
            np.testing.assert_array_equal(labeled.index, np.arange(len(X)))
            expected["separate_labeled_training"] = labeled.to_numpy()
            pipe.set_output(transform="default")
            expected["separate"] = pipe.fit(X, y, **separate).predict(X)
            expected["separate_mean"] = scale.mean_.copy()

            scale.set_fit_request(sample_weight=True)
            model.set_fit_request(sample_weight=True)
            expected["shared"] = pipe.fit(X, y, sample_weight=model_weights).predict(X)
            expected["shared_mean"] = scale.mean_.copy()
            expected["shared_training"] = pipe.fit_transform(X, y, sample_weight=model_weights)

            model.set_fit_request(sample_weight=False)
            expected["prefix_only"] = pipe.fit(X, y, sample_weight=model_weights).predict(X)
            expected["prefix_only_training"] = pipe.fit_transform(X, y, sample_weight=model_weights)
            model.set_fit_request(sample_weight=True)
            scale.set_fit_request(sample_weight=False)
            expected["declined"] = pipe.fit(X, y, sample_weight=model_weights).predict(X)
            expected["declined_mean"] = scale.mean_.copy()
            expected["empty"] = pipe.fit(X, y).predict(X)
            expected["empty_training"] = pipe.fit_transform(X, y)

            terminal = Pipeline([
                ("identity", "passthrough"),
                ("model", IsotonicRegression().set_fit_request(sample_weight=True)),
            ])
            expected["terminal_only"] = terminal.fit(X, y, sample_weight=model_weights).predict(X)
            expected["terminal_only_training"] = terminal.fit_transform(
                X, y, sample_weight=model_weights
            )
            with patch("sklearn.utils._set_output._wrap_data_with_container",
                       pinned_output._wrap_data_with_container):
                expected.update(check_nested(
                    X, y, scale_weights, model_weights, Pipeline, StandardScaler, IsotonicRegression
                ))
                expected.update(check_isotonic_prefix(
                    X, y, model_weights, scale_weights, Pipeline, IsotonicRegression
                ))
        # The supporting wheel installs the wrappers when the estimators are defined.
        with patch("sklearn.utils._set_output._wrap_data_with_container",
                   pinned_output._wrap_data_with_container):
            expected.update(check_selected_output(
                X, y, Pipeline, StandardScaler, IsotonicRegression
            ))

        outputs = actual[np.dtype(dtype).name]
        assert outputs.keys() == expected.keys()
        largest = max(
            io.close(outputs[name], value, 0, tolerance, name)
            for name, value in expected.items()
        )
        print(f"PASS: {np.dtype(dtype).name} fit metadata and isotonic output. "
              f"Maximum absolute error {largest:.3g}.")


if __name__ == "__main__":
    main()
