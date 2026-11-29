"""Compare mixed tables with the pinned sklearn compositions.

One-hot values, names and spans must match exactly. Numeric outputs default to
1e-12 absolute and relative tolerance unless a fixture specifies its own.
"""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import sklearn.compose  # Load wheel support modules before replacing pinned modules.
import sklearn.impute
from sklearn import config_context
from sklearn.base import BaseEstimator
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.utils import _array_api

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "builds/tests/compose/columns"
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

COMPOSE = "sklearn/compose/_column_transformer.py"
PIPELINE = "sklearn/pipeline.py"
IMPUTE = "sklearn/impute/_base.py"
DATA = "sklearn/preprocessing/_data.py"
ENCODERS = "sklearn/preprocessing/_encoders.py"
ENCODE = "sklearn/utils/_encode.py"
hashes = io.verify_reference([COMPOSE, PIPELINE, IMPUTE, DATA, ENCODERS, ENCODE])
encoding = io.load_pinned(ENCODE, register=True)
pipeline = io.load_pinned(PIPELINE, register=True)
compose = io.load_pinned(COMPOSE)
impute = io.load_pinned(IMPUTE)
data = io.load_pinned(DATA)
encoders = io.load_pinned(ENCODERS)
for method, source in [
    (encoding._encode, ENCODE),
    (compose.ColumnTransformer.fit_transform, COMPOSE),
    (pipeline.Pipeline.fit_transform, PIPELINE),
    (impute.SimpleImputer.fit, IMPUTE),
    (data.StandardScaler.fit, DATA),
    (encoders.OneHotEncoder.fit, ENCODERS),
]:
    io.pinned_code(method, source)

def check_mixed(case, column, train_categories, test_categories):
    train = pd.DataFrame({
        column: pd.Categorical(train_categories),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
    })
    test = pd.DataFrame({
        "age": [35.0, np.nan, 15.0],
        column: pd.Categorical(test_categories),
    })
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()),
         compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(case, model, train, test, ("labeled_transform",), labeled=True)


def check_composition(case, model, train, test, extra_outputs=(), *,
                      numeric_width=1, numeric_tolerance=1e-12, extra_sources=None, labeled=False,
                      routed_outputs=None, routed_training=None, reference_outputs=None):
    if labeled:
        io.pinned_code(model.set_output, COMPOSE)
        io.pinned_code(model._hstack, COMPOSE)
        model.set_output(transform="pandas")
    expected_fit = model.fit_transform(train)
    expected_transform = model.transform(test)
    if labeled:
        for output in [expected_fit, expected_transform]:
            assert isinstance(output, pd.DataFrame)
            assert output.columns.tolist() == model.get_feature_names_out().tolist()
            assert all(dtype == np.dtype("float64") for dtype in output.dtypes)
        expected_fit = expected_fit.to_numpy()
        expected_transform = expected_transform.to_numpy()
    routed = {}
    if routed_outputs:
        io.pinned_code(model.transform, COMPOSE)
        with config_context(enable_metadata_routing=True):
            for label, metadata in routed_outputs.items():
                value = model.transform(test, **metadata)
                routed[label] = value.to_numpy() if labeled else value
    if routed_training:
        io.pinned_code(model.fit, COMPOSE)
        with config_context(enable_metadata_routing=True):
            weighted_fit = model.fit_transform(train, **routed_training)
            if labeled:
                assert isinstance(weighted_fit, pd.DataFrame)
                assert weighted_fit.columns.tolist() == model.get_feature_names_out().tolist()
                assert all(dtype == np.dtype("float64") for dtype in weighted_fit.dtypes)
            weighted_fit = np.asarray(weighted_fit)
            weighted_transform = np.asarray(model.transform(test))
            model.fit(train, **routed_training)
            weighted_after_fit = np.asarray(model.transform(test))
        assert not np.allclose(weighted_fit[:, :numeric_width], expected_fit[:, :numeric_width])
        routed.update({
            "weighted_fit": weighted_fit,
            "weighted_parallel_fit": weighted_fit,
            "weighted_adapter_fit": weighted_fit,
            "weighted_fit_table": weighted_fit,
            "weighted_output_table": weighted_fit,
            "weighted_output_dense": weighted_fit,
            "weighted_adapter_fit_table": weighted_fit,
            "weighted_adapter_output_dense": weighted_fit,
            "weighted_adapter_output_table": weighted_fit,
            "weighted_transform": weighted_transform,
            "weighted_parallel_transform": weighted_transform,
            "weighted_after_failed_refit": weighted_transform,
            "weighted_after_fit": weighted_after_fit,
            "weighted_adapter_after_fit": weighted_after_fit,
        })
    output = io.run(ROOT, BUILD / case, capture=True).stdout
    actual = io.parse_results(output)[case]
    errors = {}
    for label, expected in [
        ("fit", expected_fit),
        ("transform", expected_transform),
        ("after_failed_refit", expected_transform),
        *((label, expected_transform) for label in extra_outputs),
        *routed.items(),
        *(reference_outputs or {}).items(),
    ]:
        errors[label] = io.close(
            actual[label][:, :numeric_width], expected[:, :numeric_width],
            numeric_tolerance, numeric_tolerance, label,
        )
        np.testing.assert_array_equal(actual[label][:, numeric_width:], expected[:, numeric_width:])
    names = [line.split("|")[1] for line in output.splitlines() if line.startswith("name|")]
    spans = {name: slice(int(start), int(stop)) for _, name, start, stop in
             (line.split("|") for line in output.splitlines() if line.startswith("span|"))}
    assert names == model.get_feature_names_out().tolist(), names
    assert spans == model.output_indices_, spans

    report = BUILD / "parity"
    report.mkdir(parents=True, exist_ok=True)
    (report / f"{case}-report.json").write_text(json.dumps({
        "revision": io.REVISION, "sources": {**hashes, **(extra_sources or {})},
        "numeric_max_errors": errors,
        "names": names, "spans": {name: [span.start, span.stop] for name, span in spans.items()},
    }, indent=2) + "\n")
    print(f"{case}: one-hot values, names and spans exact, numeric tolerance {numeric_tolerance:g}")


def check_categorical_imputation(case, *, numeric=False):
    categories = {
        "amber": 1.5, "red": 2.5, "circle": 3.5,
        "square": 4.5, "triangle": 5.5, "green": 6.5,
        "ignored": 1.5, "value": 2.5,
    }

    def categorical(values):
        if numeric:
            values = [categories[value] if value is not None else np.nan for value in values]
        return pd.Categorical(values)

    train = pd.DataFrame({
        "color": categorical(["red", None, "red", "amber", None]),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "empty": categorical([None] * 5),
        "shape": categorical(["square", "circle", None, "square", "circle"]),
    })
    test = pd.DataFrame({
        "age": [35.0, np.nan, 15.0],
        "shape": categorical([None, "triangle", "square"]),
        "color": categorical(["green", None, "amber"]),
        "empty": categorical(["ignored", None, "value"]),
    })
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()),
         compose.make_column_selector(dtype_include="number")),
        ("cat", pipeline.make_pipeline(
            impute.SimpleImputer(strategy="most_frequent"),
            encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
        ), compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(case, model, train, test, ("after_fit",))


def check_mixed_float_columns():
    train = pd.DataFrame({
        "rating": np.array([1.25, 2.5, np.nan, 1.25, 5.0], dtype=np.float32),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", None, "red"]),
        "age": [35.0, np.nan, 15.0],
        "rating": np.array([1.25, np.nan, 2.5], dtype=np.float32),
    })
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()),
         compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_float_columns", model, train, test, ("after_fit", "after_dtype_change"),
        numeric_width=2,
    )


class CopyProbe(BaseEstimator):
    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X, copy=None):
        output = X.copy()
        if copy is not None:
            value = 10 if copy else -10
            if isinstance(output, pd.DataFrame):
                output.iat[divmod(1, output.shape[1])] = value
            else:
                output.flat[1] = value
        return output

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

    def set_output(self, *, transform=None):
        return self


def check_column_terminal_output():
    train = pd.DataFrame({
        "count": np.array([-4, 0, 7, 0, 13], dtype=np.int64),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
    })
    test = pd.DataFrame({
        "age": [35.0, np.nan, 15.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": np.array([0, -4, 13], dtype=np.int64),
    })
    with config_context(enable_metadata_routing=True):
        probe = CopyProbe().set_transform_request(copy="branch_copy")
        # Keep the transform-only probe in the prefix so sklearn routes it
        # through the fit-then-transform path used for intermediate steps.
        columns = compose.ColumnTransformer([
            ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"),
                                           data.StandardScaler().set_fit_request(sample_weight="branch_weight"),
                                           probe, "passthrough"),
             compose.make_column_selector(dtype_include="number")),
            ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
             compose.make_column_selector(dtype_include="category")),
        ])
        wrapped = pipeline.make_pipeline("passthrough", columns)
        io.pinned_code(wrapped.transform, PIPELINE)
        io.pinned_code(wrapped.fit_transform, PIPELINE)
        io.pinned_code(columns.transform, COMPOSE)
        io.pinned_code(columns.fit_transform, COMPOSE)
        weights = np.arange(1.0, 6.0)
        with np.testing.assert_raises(TypeError):
            wrapped.fit_transform(train, unknown_weight=weights, branch_copy=True)
        with np.testing.assert_raises(TypeError):
            wrapped.fit_transform(train, branch_weight=weights, unknown_copy=False)
        wrapped.fit(train)
        with np.testing.assert_raises(TypeError):
            wrapped.transform(test, branch_copy=True, unknown=False)
        default = wrapped.transform(test, branch_copy=False)
        assert isinstance(default, np.ndarray)
        wrapped.set_output(transform="pandas").fit(train)
        labeled_true = wrapped.transform(test, branch_copy=True)
        labeled_false = wrapped.transform(test, branch_copy=False)
        unrouted = wrapped.transform(test)
        names = wrapped.get_feature_names_out().tolist()
        for value in (labeled_true, labeled_false, unrouted):
            assert isinstance(value, pd.DataFrame)
            assert value.columns.tolist() == names
            assert value.index.equals(test.index)
        assert labeled_true.iloc[0, 1] == 10.0
        assert labeled_false.iloc[0, 1] == -10.0

        train_default_false = wrapped.set_output(transform="default").fit_transform(
            train, branch_copy=False,
        )
        assert isinstance(train_default_false, np.ndarray)
        wrapped.set_output(transform="pandas")
        train_labeled_true = wrapped.fit_transform(train, branch_copy=True)
        train_labeled_false = wrapped.fit_transform(train, branch_copy=False)
        for value in (train_labeled_true, train_labeled_false):
            assert isinstance(value, pd.DataFrame)
            assert value.columns.tolist() == names
            assert value.index.equals(train.index)
        assert train_labeled_true.iloc[0, 1] == 10.0
        assert train_labeled_false.iloc[0, 1] == -10.0
        with np.testing.assert_raises(TypeError):
            wrapped.fit_transform(train, branch_copy=True, unknown=False)
        after_invalid_training = wrapped.transform(test)
        weighted_table = wrapped.fit_transform(train, branch_weight=weights)
        weighted_table_true = wrapped.fit_transform(train, branch_weight=weights, branch_copy=True)
        weighted_configured_false = wrapped.fit_transform(train, branch_weight=weights, branch_copy=False)
        for value in (weighted_table, weighted_table_true, weighted_configured_false):
            assert isinstance(value, pd.DataFrame)
            assert value.columns.tolist() == names
            assert value.index.equals(train.index)
        assert weighted_table_true.iloc[0, 1] == 10.0
        assert weighted_configured_false.iloc[0, 1] == -10.0
        after_weighted_fit = wrapped.transform(test)
        weighted_default = wrapped.set_output(transform="default").fit_transform(train, branch_weight=weights)
        assert isinstance(weighted_default, np.ndarray)
        assert not np.allclose(weighted_default[:, 0], train_default_false[:, 0])

    case = "column_terminal_output"
    output = io.run(ROOT, BUILD / case, capture=True).stdout
    actual = io.parse_results(output)[case]
    expected = {
        "default_false": default,
        "explicit_true": labeled_true.to_numpy(),
        "configured_false": labeled_false.to_numpy(),
        "explicit_true_mutable": labeled_true.to_numpy(),
        "unrouted": unrouted.to_numpy(),
        "train_default_false": train_default_false,
        "train_explicit_true": train_labeled_true.to_numpy(),
        "train_configured_false": train_labeled_false.to_numpy(),
        "after_invalid_training": after_invalid_training.to_numpy(),
        "weighted_table": weighted_table.to_numpy(),
        "weighted_table_true": weighted_table_true.to_numpy(),
        "weighted_configured_false": weighted_configured_false.to_numpy(),
        "after_weighted_fit": after_weighted_fit.to_numpy(),
        "weighted_default": weighted_default,
    }
    assert actual.keys() == expected.keys()
    errors = []
    for name, value in expected.items():
        errors.append(io.close(actual[name][:, :2], value[:, :2], 1e-12, 1e-12, name))
        np.testing.assert_array_equal(actual[name][:, 2:], value[:, 2:])
    actual_names = [line.split("|")[1] for line in output.splitlines() if line.startswith("name|")]
    assert actual_names == names
    print(f"{case}: {len(expected)} outputs matched, names and one-hot values exact, "
          f"maximum numeric error {max(errors):.3g}")


def check_mixed_integer_columns():
    train = pd.DataFrame({
        "count": np.array([-4, 0, 7, 0, 13], dtype=np.int64),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
    })
    test = pd.DataFrame({
        "age": [35.0, np.nan, 15.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": np.array([0, -4, 2**53 + 1], dtype=np.int64),
    })
    for kind in ["int", "int64", "integer", "signedinteger"]:
        assert compose.make_column_selector(dtype_include=kind)(train) == ["count"]
    assert compose.make_column_selector(dtype_include="floating")(train) == ["age"]
    assert compose.make_column_selector(dtype_include="unsignedinteger")(train) == []
    assert compose.make_column_selector(dtype_include="number", dtype_exclude="integer")(train) == ["age"]
    with config_context(enable_metadata_routing=True):
        probe = CopyProbe().set_transform_request(copy="train_copy")
        scaler = (data.StandardScaler()
                  .set_transform_request(copy="scale_copy")
                  .set_fit_request(sample_weight="scale_weight"))
        remainder = (data.StandardScaler().set_transform_request(copy="remainder_copy")
                     .set_fit_request(sample_weight=False))
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(probe, impute.SimpleImputer(strategy="median"), scaler),
         compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ], remainder=remainder)
    io.pinned_code(model.get_metadata_routing, COMPOSE)
    weights = np.arange(1, len(train) + 1, dtype=np.float64)
    with config_context(enable_metadata_routing=True):
        unset_remainder = compose.ColumnTransformer(model.transformers, remainder=data.StandardScaler())
        unset_remainder.fit(train)
        assert "remainder" not in unset_remainder.named_transformers_
        with np.testing.assert_raises(UnsetMetadataPassedError):
            unset_remainder.transform(test, copy=False)
        terminal = data.StandardScaler(with_mean=False, with_std=False).set_fit_request(
            sample_weight="terminal_weight",
        )
        wrapped = pipeline.make_pipeline(model, terminal)
        io.pinned_code(wrapped.fit, PIPELINE)
        with np.testing.assert_raises(TypeError):
            wrapped.fit_transform(train, other=weights)
        with np.testing.assert_raises(TypeError):
            wrapped.fit_transform(train, scale_weight=weights, terminal_weight=weights, extra=False)
        joint_fit = wrapped.fit_transform(train, scale_weight=weights, terminal_weight=weights, train_copy=False)
        with np.testing.assert_raises(TypeError):
            wrapped.fit_transform(train, other=weights, train_copy=False)
        reference_outputs = {
            "joint_pipeline_fit": joint_fit,
            "joint_pipeline_after_invalid_refit": wrapped.transform(test),
            "joint_pipeline_no_copy": wrapped.fit_transform(train, scale_weight=weights, terminal_weight=weights),
            "joint_pipeline_no_weights": wrapped.fit_transform(train, train_copy=False),
            "weighted_pipeline_fit": wrapped.fit_transform(train, scale_weight=weights, terminal_weight=weights),
            "weighted_pipeline_transform": wrapped.transform(test),
        }
        wrapped.fit(train, scale_weight=weights, terminal_weight=weights)
        reference_outputs["weighted_pipeline_after_fit"] = wrapped.transform(test)
        with np.testing.assert_raises(ValueError):
            wrapped.fit_transform(train, terminal_weight=weights[:2])
        reference_outputs["terminal_only_pipeline_fit"] = wrapped.fit_transform(train, terminal_weight=weights)
        joint = model.fit_transform(train, scale_weight=weights, train_copy=False)
        assert not np.allclose(joint[:, :2], model.fit_transform(train, train_copy=False)[:, :2])
        assert not np.allclose(joint[:, :2], model.fit_transform(train, scale_weight=weights)[:, :2])
        model.fit(train, scale_weight=weights, train_copy=False)
        joint_inference = model.transform(test)
        reference_outputs.update({
            "joint_columns_dense": joint,
            "joint_columns_table": joint,
            "joint_columns_after_fit": joint_inference,
            "joint_columns_after_invalid_refit": joint_inference,
        })
        copy_true = wrapped.fit_transform(train, train_copy=True)
        copy_false = wrapped.fit_transform(train, train_copy=False)
        assert not np.allclose(copy_true[:, :2], copy_false[:, :2])
        wrapped.fit(train, train_copy=True)
        reference_outputs.update({
            "copy_pipeline_fit_true": copy_true,
            "copy_pipeline_fit_false": copy_false,
            "copy_pipeline_after_fit": wrapped.transform(test),
        })
        with np.testing.assert_raises(TypeError):
            wrapped.fit(train, train_copy=False, extra=True)
        reference_outputs["copy_pipeline_after_failed_refit"] = wrapped.transform(test)
    check_composition(
        "mixed_integer_columns", model, train, test,
        ("after_fit", "after_dtype_change", "typed_array", "adapted", "reset"),
        numeric_width=2, labeled=True,
        routed_training={"scale_weight": weights}, reference_outputs=reference_outputs,
        routed_outputs={
            "routed_false": {"scale_copy": False},
            "routed_parallel": {"scale_copy": True},
            "routed_adapter": {"scale_copy": False},
            "routed_table": {"scale_copy": False},
            "routed_selected": {"scale_copy": True, "remainder_copy": False},
            "routed_unused_remainder": {"remainder_copy": False},
            "routed_adapter_table": {"scale_copy": False},
            "routed_adapter_default": {"scale_copy": True},
        },
    )


def check_column_training_copy():
    for bits, dtype in ((32, np.float32), (64, np.float64)):
        output = io.run(ROOT, BUILD / f"column_training_copy_float{bits}", capture=True).stdout
        outputs = io.parse_results(output)
        X = np.zeros((2, 4), dtype=dtype)[:, ::2]
        named = pd.DataFrame(X, columns=["left", "right"])
        actual = outputs[f"column_training_copy_{bits}"]
        with config_context(enable_metadata_routing=True):
            scale = data.StandardScaler(with_mean=False, with_std=False).set_transform_request(
                copy="unused_copy",
            )
            left = CopyProbe().set_transform_request(copy="left_copy")
            right = CopyProbe().set_transform_request(copy="right_copy")
            model = compose.ColumnTransformer(
                [("left", pipeline.make_pipeline(left, scale), [0])], remainder=right,
            )
            scale.set_fit_request(sample_weight="train_weight")
            joint_flags = {"left_copy": True, "right_copy": False}
            weights = np.array([1, 3], dtype=dtype)
            expected_joint = model.fit_transform(X, **joint_flags, train_weight=weights)
            nested = compose.ColumnTransformer([], remainder=model)
            np.testing.assert_array_equal(actual["joint_positional"], expected_joint)
            np.testing.assert_array_equal(
                actual["joint_nested"], nested.fit_transform(X, **joint_flags, train_weight=weights),
            )
            terminal = CopyProbe().set_transform_request(copy="final_copy")
            # The pinned Pipeline omits the final fit/transform pair from its
            # fit_transform routing map. Compose supplies that pair.
            wrapped = pipeline.make_pipeline(model, compose.ColumnTransformer([], remainder=terminal))
            with np.testing.assert_raises(TypeError):
                model.fit(X, extra=True)
            with np.testing.assert_raises(TypeError):
                wrapped.fit_transform(X, extra=False)
            for left_copy in (True, False):
                flags = {"left_copy": left_copy, "right_copy": not left_copy}
                suffix = "_true" if left_copy else "_false"
                positional = model.fit_transform(X, **flags)
                for label in ("serial", "parallel", "labeled"):
                    np.testing.assert_array_equal(actual[label + suffix], positional)
                table = model.fit_transform(named, **flags)
                assert table.dtype == dtype
                for label in ("adapter_dense", "adapter_labeled", "adapter_default", "adapter_selected"):
                    np.testing.assert_array_equal(actual[label + suffix], table)
                model.fit(named, **flags)
                np.testing.assert_array_equal(actual["adapter_after_fit" + suffix], model.transform(named))
                terminal_flags = {**flags, "final_copy": left_copy}
                np.testing.assert_array_equal(
                    actual["pipeline_positional" + suffix], wrapped.fit_transform(X, **terminal_flags),
                )
                np.testing.assert_array_equal(
                    actual["pipeline_named" + suffix], wrapped.fit_transform(named, **terminal_flags),
                )
                for label, source in (("positional", X), ("named", named)):
                    np.testing.assert_array_equal(
                        actual[f"joint_pipeline_{label}{suffix}"],
                        wrapped.fit_transform(source, train_weight=weights, **terminal_flags),
                    )
                wrapped.fit(named, **flags)
                np.testing.assert_array_equal(
                    actual["pipeline_named_after_fit" + suffix], wrapped.transform(named),
                )
            one_column = X[:, :1]
            expected = model.fit_transform(one_column, right_copy=False)
            np.testing.assert_array_equal(actual["empty_remainder"], expected)
            model.set_params(remainder=CopyProbe())
            with np.testing.assert_raises(UnsetMetadataPassedError):
                model.fit_transform(one_column, copy=False)
            direct = compose.ColumnTransformer([], remainder=scale)
            with np.testing.assert_raises(TypeError):
                direct.fit_transform(X, unused_copy=False)
        np.testing.assert_array_equal(X, np.zeros_like(X))
        print(f"column_training_copy Float{bits}: {len(actual)} outputs match exactly")


def check_supervised_training_metadata():
    isotonic_source = "sklearn/isotonic.py"
    io.verify_reference([isotonic_source])
    isotonic = io.load_pinned(isotonic_source).IsotonicRegression
    io.pinned_code(isotonic.fit, isotonic_source)
    io.pinned_code(pipeline.Pipeline.fit, PIPELINE)
    for dtype in (np.float32, np.float64):
        binary = BUILD / f"column_supervised_metadata_{np.dtype(dtype).name}"
        outputs = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
        X = np.zeros((2, 1), dtype=dtype)
        named = pd.DataFrame(X, columns=["left"])
        y = np.array([0, 8], dtype=dtype)
        weights = np.array([1, 3], dtype=dtype)
        with config_context(enable_metadata_routing=True):
            probe = CopyProbe().set_transform_request(copy="train_copy")
            scaler = data.StandardScaler().set_fit_request(sample_weight="scale_weight")
            branch = pipeline.make_pipeline(probe, scaler)
            columns = compose.ColumnTransformer([("left", branch, [0])])
            model = isotonic().set_fit_request(sample_weight="model_weight")
            inner = pipeline.make_pipeline(columns, model)
            outer = pipeline.Pipeline([("identity", "passthrough"), ("tail", inner)])
            metadata = {"scale_weight": weights, "model_weight": weights}
            positional = outer.fit(X, y, **metadata, train_copy=False).predict(X)
            branch_mean = columns.named_transformers_["left"][-1].mean_.copy()
            named_output = inner.fit(named, y, **metadata, train_copy=True).predict(named)
            with np.testing.assert_raises(TypeError):
                inner.fit(named, y, **metadata, train_copy=False, unexpected=weights)
            with np.testing.assert_raises(TypeError):
                inner.fit(named, y, **metadata, unexpected=True)
            expected = {
                "positional": positional,
                "branch_mean": branch_mean,
                "named": named_output,
                "after_invalid_refits": inner.predict(named),
                "empty_copy": inner.fit(named, y, **metadata).predict(named),
                "empty_weights": inner.fit(named, y, train_copy=False).predict(named),
            }
            positional = outer.fit_transform(X, y, **metadata, train_copy=False)
            branch_mean = columns.named_transformers_["left"][-1].mean_.copy()
            named_output = inner.fit_transform(named, y, **metadata, train_copy=True)
            with np.testing.assert_raises(TypeError):
                inner.fit_transform(named, y, **metadata, train_copy=False, unexpected=weights)
            with np.testing.assert_raises(TypeError):
                inner.fit_transform(named, y, **metadata, unexpected=True)
            expected_projection = {
                "positional": positional,
                "branch_mean": branch_mean,
                "named": named_output,
                "after_invalid_refits": inner.predict(named),
                "empty_copy": inner.fit_transform(named, y, **metadata),
                "empty_weights": inner.fit_transform(named, y, train_copy=False),
            }
        for case, values in (
            ("supervised_training_metadata", expected),
            ("supervised_training_projection", expected_projection),
        ):
            actual = outputs[f"{case}_{np.dtype(dtype).name}"]
            assert actual.keys() == values.keys()
            for key, value in values.items():
                np.testing.assert_array_equal(actual[key], value, err_msg=key)
            print(f"{case} {np.dtype(dtype).name}: {len(actual)} outputs match exactly")


def check_mixed_boolean_columns():
    train = pd.DataFrame({
        "active": np.array([True, False, True, False, True], dtype=bool),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
    })
    test = pd.DataFrame({
        "age": [35.0, np.nan, 15.0],
        "color": pd.Categorical(["green", None, "red"]),
        "active": np.array([False, True, False], dtype=bool),
    })
    selector = compose.make_column_selector
    dense_kinds = ["number", "bool"]
    assert selector(dtype_include="bool")(train) == ["active"]
    assert selector(dtype_include="number")(train) == ["age"]
    assert selector(dtype_include=dense_kinds)(train) == ["active", "age"]
    assert selector(dtype_exclude="bool")(train) == ["age", "color"]
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()),
         selector(dtype_include=dense_kinds)),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_boolean_columns", model, train, test, ("after_fit",), numeric_width=2,
    )


def check_mixed_numeric_categories():
    large = 2**53
    train = pd.DataFrame({
        "product": np.array([large + 1, large, large + 1, -2, large], dtype=np.int64),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
    })
    test = pd.DataFrame({
        "age": [35.0, np.nan, 15.0],
        "product": np.array([large + 2, large, large + 1], dtype=np.int64),
    })
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()),
         compose.make_column_selector(dtype_include="floating")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include=["int64", "category"])),
    ])
    check_composition(
        "mixed_numeric_categories", model, train, test, ("with_extra_categories", "after_fit"),
    )


def check_mixed_raw_float_categories():
    train = pd.DataFrame({
        "rating": [1.25, np.nan, 2.5, 1.25, 2.5],
        "band": [3.5, 4.5, 3.5, 4.5, 3.5],
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
    })
    test = pd.DataFrame({
        "band": [4.5, 3.5, 9.5],
        "age": [35.0, np.nan, 15.0],
        "rating": [7.5, np.nan, 2.5],
    })
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()), ["age"]),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["rating", "band"]),
    ])
    check_composition("mixed_raw_float_categories", model, train, test)


def check_mixed_raw_string_categories():
    indexing_source = "sklearn/utils/_indexing.py"
    reference = io.verify_reference([indexing_source])
    select_rows = io.load_pinned(indexing_source)._safe_indexing
    io.pinned_code(select_rows, indexing_source)
    train = pd.DataFrame({
        "color": pd.Series(["red", "", "bleu", "café", ""], dtype=object),
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "group": pd.Series(["A", None, "B", "A", None], dtype=object),
    })
    test = pd.DataFrame({
        "group": ["B", "A", "C"],
        "age": [35.0, np.nan, 15.0],
        "color": ["", "green", "café"],
        "unused": ["", "", ""],
    })
    train = select_rows(train, [3, 0, 1, 1, 4, 2])
    test = select_rows(test, [2, 1, 0, 2])
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), data.StandardScaler()),
         compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include=object)),
    ])
    check_composition(
        "mixed_raw_string_categories", model, train, test, ("after_fit",), extra_sources=reference,
    )


def check_mixed_cluster_names():
    source = "sklearn/cluster/_agglomerative.py"
    transform_source = "sklearn/cluster/_feature_agglomeration.py"
    kmeans_source = "sklearn/cluster/_kmeans.py"
    base_source = "sklearn/base.py"
    validation_source = "sklearn/utils/validation.py"
    reference = io.verify_reference([source, transform_source, kmeans_source, base_source, validation_source])
    io.load_pinned(transform_source, register=True)
    agglomeration = io.load_pinned(source).FeatureAgglomeration
    kmeans = io.load_pinned(kmeans_source).KMeans
    base = io.load_pinned(base_source)
    validation = io.load_pinned(validation_source)
    # The fitted class inherits its naming method from sklearn.base.
    base._generate_get_feature_names_out = validation._generate_get_feature_names_out
    agglomeration.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    kmeans.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    io.pinned_code(agglomeration.fit, source)
    io.pinned_code(agglomeration.transform, transform_source)
    io.pinned_code(agglomeration.get_feature_names_out, base_source)
    io.pinned_code(kmeans.fit, kmeans_source)
    io.pinned_code(kmeans.fit_transform, kmeans_source)
    io.pinned_code(kmeans.transform, kmeans_source)
    io.pinned_code(kmeans.get_feature_names_out, base_source)
    train = pd.DataFrame({
        "left": [2.0, 4.0, 8.0, 16.0],
        "color": pd.Categorical(["blue", "red", "blue", "red"]),
        "right": [4.0, 6.0, 10.0, 18.0],
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["red", "green"]),
        "right": [8.0, 12.0],
        "left": [4.0, 8.0],
    })
    numeric_columns = compose.make_column_selector(dtype_include="number")
    initial_centers = np.array([[2.0, 4.0], [16.0, 18.0]])
    model = compose.ColumnTransformer([
        ("pool", agglomeration(n_clusters=1), numeric_columns),
        ("distance", kmeans(n_clusters=2, init=initial_centers, n_init=1, random_state=0), numeric_columns),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
    ])
    check_composition("mixed_cluster_names", model, train, test, numeric_width=3, extra_sources=reference)


def check_mixed_feature_union():
    pca_source = "sklearn/decomposition/_pca.py"
    pca_base_source = "sklearn/decomposition/_base.py"
    base_source = "sklearn/base.py"
    array_source = "sklearn/utils/_array_api.py"
    reference = io.verify_reference([pca_source, pca_base_source, base_source, array_source])
    pinned_array = io.load_pinned(array_source)
    base_pca = io.load_pinned(pca_base_source)
    # The support wheel lacks _cov, which the pinned PCA module imports.
    with patch.object(_array_api, "_cov", pinned_array._cov, create=True), patch.dict(
        sys.modules, {"sklearn.decomposition._base": base_pca},
    ):
        pca = io.load_pinned(pca_source).PCA
    base = io.load_pinned(base_source)
    pca.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, source in [
        (pca.fit_transform, pca_source),
        (pca._fit_full, pca_source),
        (pca.transform, pca_base_source),
        (pca.get_feature_names_out, base_source),
        (pipeline.FeatureUnion.fit_transform, PIPELINE),
        (pipeline.FeatureUnion.get_feature_names_out, PIPELINE),
        (pipeline.Pipeline.get_feature_names_out, PIPELINE),
        (compose.ColumnTransformer.get_feature_names_out, COMPOSE),
    ]:
        io.pinned_code(method, source)

    train = pd.DataFrame({
        "age": [10.0, np.nan, 30.0, 40.0, 20.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
        "visits": [2.0, 7.0, 4.0, 6.0, np.nan],
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", None, "red"]),
        "visits": [8.0, np.nan, 4.0],
        "age": [35.0, np.nan, 15.0],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        pipeline.make_union(data.StandardScaler(), pca(n_components=1, svd_solver="full")),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
    ])
    check_composition(
        "mixed_feature_union", model, train, test, numeric_width=3, extra_sources=reference, labeled=True,
    )


def check_mixed_fourier():
    source = "sklearn/kernel_approximation.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    kernels = io.load_pinned(source)
    base = io.load_pinned(base_source)
    for sampler in [kernels.RBFSampler, kernels.SkewedChi2Sampler]:
        sampler.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
        io.pinned_code(sampler.fit, source)
        io.pinned_code(sampler.transform, source)
        io.pinned_code(sampler.get_feature_names_out, base_source)
    train = pd.DataFrame({
        "age": [1.0, np.nan, 3.0, 4.0, 2.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
        "visits": [2.0, 7.0, 4.0, 6.0, np.nan],
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", None, "red"]),
        "visits": [8.0, np.nan, 4.0],
        "age": [3.5, np.nan, 1.5],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        pipeline.make_union(
            kernels.RBFSampler(n_components=2, random_state=17),
            kernels.SkewedChi2Sampler(n_components=2, random_state=23),
        ),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
    ])
    # The fixed seeds and bounded inputs keep the Fourier phases small enough
    # for the usual mixed-case tolerance.
    check_composition(
        "mixed_fourier", model, train, test, numeric_width=4, extra_sources=reference,
        labeled=True,
    )


def check_mixed_additive_chi2():
    source = "sklearn/kernel_approximation.py"
    reference = io.verify_reference([source])
    sampler = io.load_pinned(source).AdditiveChi2Sampler
    for method in [sampler.fit, sampler.transform, sampler._transform_dense, sampler.get_feature_names_out]:
        io.pinned_code(method, source)
    train = pd.DataFrame({
        "age": [0.0, np.nan, 3.0, 4.0, 2.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
        "visits": [2.0, 7.0, 4.0, 6.0, np.nan],
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", None, "red"]),
        "visits": [8.0, np.nan, 0.0],
        "age": [3.5, np.nan, 1.5],
    })
    model = compose.ColumnTransformer([
        ("num", pipeline.make_pipeline(impute.SimpleImputer(strategy="median"), sampler()),
         compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_additive_chi2", model, train, test, ("cloned_transform",),
        numeric_width=6, extra_sources=reference, labeled=True,
    )


def check_mixed_kernel_maps():
    source = "sklearn/kernel_approximation.py"
    pairwise_source = "sklearn/metrics/pairwise.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, pairwise_source, base_source])
    kernels = io.load_pinned(source)
    pairwise = io.load_pinned(pairwise_source)
    base = io.load_pinned(base_source)
    kernels.pairwise_kernels = pairwise.pairwise_kernels
    io.pinned_code(pairwise.pairwise_kernels, pairwise_source)
    io.pinned_code(pairwise.PAIRWISE_KERNEL_FUNCTIONS["rbf"], pairwise_source)
    for mapper in [kernels.Nystroem, kernels.PolynomialCountSketch]:
        mapper.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
        io.pinned_code(mapper.fit, source)
        io.pinned_code(mapper.transform, source)
        io.pinned_code(mapper.get_feature_names_out, base_source)

    train = pd.DataFrame({
        "age": [1.0, np.nan, 3.0, 4.0, 2.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
        "visits": [2.0, 7.0, 4.0, 6.0, np.nan],
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", None, "red"]),
        "visits": [8.0, np.nan, 4.0],
        "age": [3.5, np.nan, 1.5],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        pipeline.make_union(
            kernels.Nystroem(gamma=0.25, n_components=2, random_state=17),
            kernels.PolynomialCountSketch(coef0=1.0, n_components=5, random_state=23),
        ),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    # The small, well-conditioned basis and bounded sketch values allow the
    # existing 1e-12 tolerance despite differences in the SVD and FFT routines.
    check_composition(
        "mixed_kernel_maps", model, train, test, ("cloned_transform",),
        numeric_width=7, extra_sources=reference, labeled=True,
    )


def check_mixed_rbm():
    source = "sklearn/neural_network/_rbm.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    rbm = io.load_pinned(source).BernoulliRBM
    base = io.load_pinned(base_source)
    rbm.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (rbm.fit, source),
        (rbm._fit, source),
        (rbm.transform, source),
        (rbm.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "left": [0.0, np.nan, 1.0, 0.5, 0.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
        "right": [1.0, 0.0, 0.0, 1.0, np.nan],
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", None, "red"]),
        "right": [1.0, np.nan, 0.0],
        "left": [0.5, np.nan, 0.25],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        rbm(n_components=2, batch_size=2, n_iter=3, random_state=17),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_rbm", model, train, test, ("cloned_transform",),
        numeric_width=2, extra_sources=reference, labeled=True,
    )


def check_mixed_truncated_svd():
    source = "sklearn/decomposition/_truncated_svd.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    svd = io.load_pinned(source).TruncatedSVD
    base = io.load_pinned(base_source)
    svd.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (svd.fit_transform, source),
        (svd.transform, source),
        (svd.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "left": [2.0, np.nan, 8.0, 5.0, 1.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
        "right": [1.0, 4.0, 3.0, 7.0, np.nan],
    })
    test = pd.DataFrame({
        "color": pd.Categorical(["green", None, "red"]),
        "right": [1.0, np.nan, 3.0],
        "left": [5.0, np.nan, 2.0],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"), svd(n_components=1, random_state=17),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_truncated_svd", model, train, test, ("cloned_transform",),
        extra_sources=reference, labeled=True,
    )


def check_mixed_incremental_pca():
    source = "sklearn/decomposition/_incremental_pca.py"
    pca_source = "sklearn/decomposition/_base.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, pca_source, base_source])
    pca_base = io.load_pinned(pca_source, register=True)._BasePCA
    ipca = io.load_pinned(source).IncrementalPCA
    base = io.load_pinned(base_source)
    ipca.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (ipca.fit, source),
        (ipca.partial_fit, source),
        (ipca.transform, source),
        (pca_base._transform, pca_source),
        (ipca.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "count": [2, 3, 7, 8, 10, 12],
        "reading": [1.0, np.nan, 2.0, 4.0, 5.0, 7.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue", "amber"]),
    })
    test = pd.DataFrame({
        "reading": [np.nan, 4.0, 3.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": [0, 6, 9],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        ipca(n_components=1, whiten=True, batch_size=3),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_incremental_pca", model, train, test, ("cloned_transform",),
        extra_sources=reference, labeled=True,
    )


def check_mixed_kernel_pca():
    source = "sklearn/decomposition/_kernel_pca.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    kpca = io.load_pinned(source).KernelPCA
    base = io.load_pinned(base_source)
    kpca.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (kpca.fit, source),
        (kpca.fit_transform, source),
        (kpca._fit_transform_in_place, source),
        (kpca.transform, source),
        (kpca.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "count": [2, 3, 7, 8, 10, 12],
        "reading": [1.0, np.nan, 2.0, 4.0, 5.0, 7.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue", "amber"]),
    })
    test = pd.DataFrame({
        "reading": [np.nan, 4.0, 3.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": [0, 6, 9],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        kpca(n_components=2, kernel="rbf", gamma=0.025, eigen_solver="dense"),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_kernel_pca", model, train, test, ("cloned_transform",),
        numeric_width=2, extra_sources=reference, labeled=True,
    )


def check_mixed_fastica():
    source = "sklearn/decomposition/_fastica.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    ica = io.load_pinned(source).FastICA
    base = io.load_pinned(base_source)
    ica.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (ica.fit, source),
        (ica.fit_transform, source),
        (ica._fit_transform, source),
        (ica.transform, source),
        (ica.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "count": [2, 3, 7, 8, 10, 12],
        "reading": [1.0, np.nan, 2.0, 4.0, 5.0, 7.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue", "amber"]),
    })
    test = pd.DataFrame({
        "reading": [np.nan, 4.0, 3.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": [0, 6, 9],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        ica(n_components=2, random_state=0),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_fastica", model, train, test, ("cloned_transform",),
        numeric_width=2, extra_sources=reference, labeled=True,
    )


def check_mixed_factor_analysis():
    source = "sklearn/decomposition/_factor_analysis.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    factor_analysis = io.load_pinned(source).FactorAnalysis
    base = io.load_pinned(base_source)
    factor_analysis.fit_transform = base.TransformerMixin.fit_transform
    factor_analysis.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (factor_analysis.fit, source),
        (factor_analysis.fit_transform, base_source),
        (factor_analysis.transform, source),
        (factor_analysis.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "count": [2, 3, 7, 8, 10, 12],
        "reading": [1.0, np.nan, 2.0, 4.0, 5.0, 7.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue", "amber"]),
    })
    test = pd.DataFrame({
        "reading": [np.nan, 4.0, 3.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": [0, 6, 9],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        factor_analysis(n_components=1, random_state=0),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_factor_analysis", model, train, test, ("cloned_transform",),
        extra_sources=reference, labeled=True,
    )


def check_mixed_minibatch_nmf():
    source = "sklearn/decomposition/_nmf.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    minibatch_nmf = io.load_pinned(source).MiniBatchNMF
    base = io.load_pinned(base_source)
    minibatch_nmf.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (minibatch_nmf.fit_transform, source),
        (minibatch_nmf._minibatch_step, source),
        (minibatch_nmf.transform, source),
        (minibatch_nmf.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "count": [2, 3, 7, 8, 10, 12],
        "reading": [1.0, np.nan, 2.0, 4.0, 5.0, 7.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue", "amber"]),
    })
    test = pd.DataFrame({
        "reading": [np.nan, 4.0, 3.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": [0, 6, 9],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        minibatch_nmf(
            n_components=2, init="random", batch_size=3, max_iter=20,
            tol=0.0, max_no_improvement=None, random_state=0,
        ),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_minibatch_nmf", model, train, test, ("cloned_transform",),
        numeric_width=2, numeric_tolerance=1e-9, extra_sources=reference, labeled=True,
    )


def check_mixed_lda():
    source = "sklearn/decomposition/_lda.py"
    cython_source = "sklearn/decomposition/_online_lda_fast.pyx"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, cython_source, base_source])
    sys.path.insert(0, str(ROOT / "families/decomposition/tests/support"))
    from oracle import compile_pinned_extension, load_pinned

    fast = compile_pinned_extension(cython_source)
    lda = load_pinned(source, extensions={"_online_lda_fast": fast}).LatentDirichletAllocation
    base = io.load_pinned(base_source)
    lda.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (lda.fit, source),
        (lda.fit_transform, source),
        (lda._em_step, source),
        (lda.transform, source),
        (lda.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "count": [12, 10, 7, 3, 2, 1],
        "reading": [0.0, np.nan, 2.0, 7.0, 8.0, 12.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue", "amber"]),
    })
    test = pd.DataFrame({
        "reading": [np.nan, 0.0, 3.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": [0, 0, 9],
    })
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        lda(n_components=2, learning_method="online", batch_size=3, max_iter=8, random_state=0),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    check_composition(
        "mixed_lda", model, train, test, ("cloned_transform",),
        numeric_width=2, numeric_tolerance=1e-7, extra_sources=reference, labeled=True,
    )


def check_mixed_sparse_coder():
    source = "sklearn/decomposition/_dict_learning.py"
    base_source = "sklearn/base.py"
    reference = io.verify_reference([source, base_source])
    coding = io.load_pinned(source)
    base = io.load_pinned(base_source)
    coder = coding.SparseCoder
    coder.get_feature_names_out = base.ClassNamePrefixFeaturesOutMixin.get_feature_names_out
    for method, path in [
        (coder.fit, source),
        (coder.transform, source),
        (coder._transform, source),
        (coding.sparse_encode, source),
        (coding._sparse_encode_precomputed, source),
        (coder.get_feature_names_out, base_source),
    ]:
        io.pinned_code(method, path)

    train = pd.DataFrame({
        "count": [2, -1, 3, 0, 1],
        "reading": [0.0, np.nan, -2.0, 1.0, 4.0],
        "color": pd.Categorical(["red", "blue", "red", "amber", "blue"]),
    })
    test = pd.DataFrame({
        "reading": [np.nan, 0.5, -3.0],
        "color": pd.Categorical(["green", None, "red"]),
        "count": [-2, 0, 2],
    })
    dictionary = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]])
    numeric = pipeline.make_pipeline(
        impute.SimpleImputer(strategy="median"),
        coder(dictionary, transform_algorithm="threshold", transform_alpha=0.5),
    )
    model = compose.ColumnTransformer([
        ("num", numeric, compose.make_column_selector(dtype_include="number")),
        ("cat", encoders.OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
         compose.make_column_selector(dtype_include="category")),
    ])
    # Inputs, median, dictionary and threshold are exactly representable.
    check_composition(
        "mixed_sparse_coder", model, train, test, ("cloned_transform",),
        numeric_width=3, numeric_tolerance=0.0, extra_sources=reference, labeled=True,
    )


if __name__ == "__main__":
    check_mixed("mixed", "color", ["red", "blue", "red", "amber", "blue"], ["green", None, "red"])
    check_mixed_numeric_categories()
    check_mixed_raw_float_categories()
    check_mixed_raw_string_categories()
    check_categorical_imputation("mixed_categorical_impute")
    check_categorical_imputation("mixed_numeric_impute", numeric=True)
    check_mixed_float_columns()
    check_mixed_integer_columns()
    check_column_terminal_output()
    check_column_training_copy()
    check_supervised_training_metadata()
    check_mixed_boolean_columns()
    check_mixed_cluster_names()
    check_mixed_feature_union()
    check_mixed_fourier()
    check_mixed_additive_chi2()
    check_mixed_kernel_maps()
    check_mixed_rbm()
    check_mixed_truncated_svd()
    check_mixed_incremental_pca()
    check_mixed_kernel_pca()
    check_mixed_fastica()
    check_mixed_factor_analysis()
    check_mixed_minibatch_nmf()
    check_mixed_lda()
    check_mixed_sparse_coder()
