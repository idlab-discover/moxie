"""Compare dense and labeled pipeline projections with pinned sklearn."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "builds/tests/pipeline"
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

PIPELINE = "sklearn/pipeline.py"
FROZEN = "sklearn/frozen/_frozen.py"
COMPOSE = "sklearn/compose/_column_transformer.py"
PREPROCESSING = "sklearn/preprocessing/_data.py"
POLYNOMIAL = "sklearn/preprocessing/_polynomial.py"
DISCRETIZATION = "sklearn/preprocessing/_discretization.py"
hashes = io.verify_reference([PIPELINE, FROZEN, COMPOSE, PREPROCESSING, POLYNOMIAL, DISCRETIZATION])
pipeline = io.load_pinned(PIPELINE)
FrozenEstimator = io.load_pinned(FROZEN).FrozenEstimator
compose = io.load_pinned(COMPOSE)
scalers = io.load_pinned(PREPROCESSING)
polynomial = io.load_pinned(POLYNOMIAL)
discretization = io.load_pinned(DISCRETIZATION)
io.pinned_code(pipeline.Pipeline.inverse_transform, PIPELINE)
io.pinned_code(pipeline.Pipeline.transform, PIPELINE)
io.pinned_code(pipeline.Pipeline.fit, PIPELINE)
io.pinned_code(pipeline.Pipeline.fit_transform, PIPELINE)
io.pinned_code(pipeline.Pipeline.n_features_in_.fget, PIPELINE)
io.pinned_code(scalers.StandardScaler.inverse_transform, PREPROCESSING)
io.pinned_code(scalers.StandardScaler.transform, PREPROCESSING)
io.pinned_code(scalers.MinMaxScaler.inverse_transform, PREPROCESSING)
for estimator in (scalers.Normalizer, scalers.Binarizer, scalers.KernelCenterer):
    io.pinned_code(estimator.transform, PREPROCESSING)
io.pinned_code(polynomial.PolynomialFeatures.transform, POLYNOMIAL)
io.pinned_code(polynomial.PolynomialFeatures.get_feature_names_out, POLYNOMIAL)
io.pinned_code(polynomial.SplineTransformer.fit, POLYNOMIAL)
io.pinned_code(polynomial.SplineTransformer.transform, POLYNOMIAL)
io.pinned_code(discretization.KBinsDiscretizer.fit, DISCRETIZATION)
io.pinned_code(discretization.KBinsDiscretizer.transform, DISCRETIZATION)
io.pinned_code(compose.ColumnTransformer.fit_transform, COMPOSE)


def selected_projection_cases(X):
    features = polynomial.PolynomialFeatures()
    tail = pipeline.make_pipeline(scalers.MinMaxScaler(), features)
    pipe = pipeline.make_pipeline(scalers.StandardScaler(), tail)
    query = np.array([[0, 5], [7, 0]], dtype=X.dtype)
    training = pipe.fit_transform(X)
    projected = pipe.transform(query)
    assert training.dtype == projected.dtype == X.dtype
    assert list(features.get_feature_names_out()) == ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    with config_context(enable_metadata_routing=True):
        pipe[0].set_transform_request(copy="scale_copy")
        routed = pipe.transform(query.copy(), scale_copy=False)
    return {
        "routed_table_query": routed,
        "routed_selected_query": routed,
        "routed_input_after": query,
        "selected_default_training": training,
        "labeled_training": training,
        "labeled_query": projected,
        "selected_table_training": pipeline.clone(pipe).fit_transform(X, X.copy()),
        "selected_table_query": projected,
        "ordinary_transform": projected,
        "selected_default_query": projected,
        "selected_refit_training": pipe.fit_transform(query),
    }


def training_projection_copy_cases(X):
    with config_context(enable_metadata_routing=True):
        first = scalers.StandardScaler().fit(X).set_transform_request(copy="first_copy")
        inner = scalers.StandardScaler(with_mean=False).fit(X).set_transform_request(copy="inner_copy")
        features = polynomial.PolynomialFeatures()
        pipe = pipeline.make_pipeline(
            FrozenEstimator(first),
            pipeline.make_pipeline(FrozenEstimator(inner), features),
        )
        flags = {"first_copy": False, "inner_copy": True}
        labeled = pipe.fit_transform(X.copy(), **flags)
        dense = pipe.fit_transform(X.copy(), X.copy(), **flags)
        fresh = pipeline.clone(pipe)
        selected = fresh.fit_transform(X.copy(), first_copy=True, inner_copy=False)
        empty = fresh.fit_transform(X.copy())
    assert all(value.dtype == X.dtype for value in (labeled, dense, selected, empty))
    assert list(features.get_feature_names_out()) == ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    return {
        "training_copy_labeled": labeled,
        "training_copy_dense": dense,
        "training_copy_selected": selected,
        "training_copy_empty": empty,
        "training_copy_input_after": X,
    }


def weighted_projection_cases(X):
    first = scalers.StandardScaler()
    last = scalers.StandardScaler()
    first_weights = np.array([1, 2, 3], dtype=X.dtype)
    last_weights = np.array([3, 2, 1], dtype=X.dtype)
    with config_context(enable_metadata_routing=True):
        first.set_fit_request(sample_weight="first_weight")
        last.set_fit_request(sample_weight="last_weight")
        pipe = pipeline.make_pipeline(
            pipeline.make_pipeline(first, "passthrough"),
            pipeline.make_pipeline("passthrough", last),
        )
        weights = {"first_weight": first_weights, "last_weight": last_weights}
        fitted = pipeline.clone(pipe)
        fit = fitted.fit(X, X.copy(), **weights).transform(X)
        fit_refit = fitted.fit(X, last_weight=last_weights).transform(X)
        fit_empty = fitted.fit(X).transform(X)
        training = pipe.fit_transform(X, **weights)
        selected = pipeline.clone(pipe).fit_transform(X, X.copy(), **weights)
        refitted = pipe.fit_transform(X, last_weight=last_weights)
        unweighted = pipe.fit_transform(X)
        scale = scalers.StandardScaler().set_fit_request(sample_weight=True)
        features = pipeline.make_pipeline(scale, polynomial.PolynomialFeatures())
        prefix_only = features.fit_transform(X, sample_weight=first_weights)
    assert training.dtype == selected.dtype == refitted.dtype == unweighted.dtype == X.dtype
    return {
        "weighted_fit": fit,
        "weighted_fit_refit": fit_refit,
        "weighted_fit_empty": fit_empty,
        "weighted_fit_transform": training,
        "weighted_fit_transform_refit": refitted,
        "weighted_fit_transform_empty": unweighted,
        "weighted_training_table": training,
        "weighted_training_dense": training,
        "weighted_training_selected": selected,
        "weighted_training_refit": refitted,
        "weighted_training_empty": unweighted,
        "weighted_prefix_only": prefix_only,
    }


def joint_projection_cases(X):
    weights = np.array([1, 2, 3], dtype=X.dtype)
    with config_context(enable_metadata_routing=True):
        scale = scalers.StandardScaler().set_fit_request(sample_weight="scale_weight")
        fixed = scalers.StandardScaler(with_mean=False).fit(X)
        fixed.set_transform_request(copy="inner_copy")
        features = polynomial.PolynomialFeatures()
        pipe = pipeline.make_pipeline(
            scale, pipeline.make_pipeline(FrozenEstimator(fixed), features),
        )
        joint = pipe.fit_transform(X.copy(), scale_weight=weights, inner_copy=False)
        selected = pipe.fit_transform(X.copy(), X.copy(), scale_weight=weights, inner_copy=False)
        weights_only = pipe.fit_transform(X.copy(), scale_weight=weights)
        copy_only = pipe.fit_transform(X.copy(), inner_copy=False)
        last = scalers.StandardScaler().set_fit_request(sample_weight="last_weight")
        nested = pipeline.make_pipeline(
            pipeline.clone(scale), pipeline.make_pipeline(FrozenEstimator(fixed), last),
        )
        weighted_terminal = nested.fit_transform(
            X.copy(), scale_weight=weights, last_weight=weights[::-1].copy(), inner_copy=False,
        )
    assert all(values.dtype == X.dtype for values in (joint, selected, weights_only, copy_only, weighted_terminal))
    assert list(features.get_feature_names_out()) == ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    return {
        "joint_training_table": joint,
        "joint_training_dense": joint,
        "joint_training_selected": selected,
        "joint_training_weights_only": weights_only,
        "joint_training_copy_only": copy_only,
        "joint_training_weighted_terminal": weighted_terminal,
        "joint_training_input_after": X,
    }


def spline_weight_cases(X):
    weights = np.array([0, 1, 1], dtype=X.dtype)
    with config_context(enable_metadata_routing=True):
        spline = polynomial.SplineTransformer(n_knots=3, degree=1)
        spline.set_fit_request(sample_weight="knot_weight")
        prefix = pipeline.make_pipeline(spline, "passthrough")
        weighted = prefix.fit_transform(X, knot_weight=weights)
        unweighted = prefix.fit_transform(X)
        refitted = prefix.fit(X, knot_weight=weights).transform(X)
        spline.set_fit_request(sample_weight=True)
        terminal = pipeline.make_pipeline("passthrough", spline)
        selected = terminal.fit_transform(X, sample_weight=weights)
        columns = compose.ColumnTransformer([("spline", spline, [0])])
        projected = columns.fit_transform(X, sample_weight=weights)
    assert weighted.dtype == unweighted.dtype == refitted.dtype == selected.dtype == projected.dtype == X.dtype
    assert list(columns.get_feature_names_out()) == [f"spline__x0_sp_{i}" for i in range(3)]
    assert not np.array_equal(weighted, unweighted)
    return {
        "spline_weighted_prefix": weighted,
        "spline_unweighted_refit": unweighted,
        "spline_weighted_refit": refitted,
        "spline_weighted_terminal": selected,
        "spline_weighted_columns": projected,
    }


def discretizer_weight_cases(X):
    weights = np.array([0, 1, 1], dtype=X.dtype)
    with config_context(enable_metadata_routing=True):
        bins = discretization.KBinsDiscretizer(3, encode="ordinal", strategy="uniform")
        bins.set_fit_request(sample_weight="bin_weight")
        prefix = pipeline.make_pipeline(bins, "passthrough")
        weighted = prefix.fit_transform(X, bin_weight=weights)
        unweighted = prefix.fit_transform(X)
        refitted = prefix.fit(X, bin_weight=weights).transform(X)
        columns = compose.ColumnTransformer([("bins", bins, [0])])
        projected = columns.fit_transform(X, bin_weight=weights)
        bins.set_fit_request(sample_weight=True)
        terminal = pipeline.make_pipeline("passthrough", bins)
        selected = terminal.fit_transform(X, sample_weight=weights)
    assert list(columns.get_feature_names_out()) == ["bins__x0"]
    assert not np.array_equal(weighted, unweighted)
    assert all(value.dtype == X.dtype for value in (weighted, unweighted, refitted, projected, selected))
    return {
        "bins_weighted_prefix": weighted,
        "bins_unweighted_refit": unweighted,
        "bins_weighted_refit": refitted,
        "bins_weighted_terminal": selected,
        "bins_weighted_columns": projected,
    }


def terminal_projection_copy_cases(X):
    with config_context(enable_metadata_routing=True):
        prefix = scalers.StandardScaler().set_transform_request(copy="prefix_copy")
        terminal = scalers.StandardScaler().set_transform_request(copy="terminal_copy")
        pipe = pipeline.make_pipeline(
            scalers.MinMaxScaler(), pipeline.make_pipeline(prefix, terminal),
        ).fit(X)
        query = X.copy()
        labeled = pipe.transform(query, terminal_copy=False)
        dense = pipe.transform(query, terminal_copy=True, prefix_copy=False)
        prefix.set_transform_request(copy=True)
        terminal.set_transform_request(copy=True)
        selected_table = pipe.transform(query, copy=False)
    assert labeled.dtype == dense.dtype == selected_table.dtype == X.dtype
    assert list(pipe.get_feature_names_out()) == ["x0", "x1"]
    return {
        "terminal_copy_table": labeled,
        "terminal_copy_selected_dense": dense,
        "terminal_copy_selected_table": selected_table,
        "terminal_copy_input_after": query,
    }


def simple_copy_cases(dtype):
    X = np.array([[0, 2], [3, 0]], dtype=dtype)
    with config_context(enable_metadata_routing=True):
        normalizer = scalers.Normalizer().set_transform_request(copy="norm_copy")
        binarizer = scalers.Binarizer(threshold=0.5).set_transform_request(copy="binary_copy")
        centerer = scalers.KernelCenterer().set_transform_request(copy="kernel_copy")
        pipe = pipeline.make_pipeline(normalizer, pipeline.make_pipeline(binarizer, centerer))
        pipe.fit(X)
        projected = pipe.transform(X.copy(), norm_copy=False, binary_copy=True, kernel_copy=False)
    assert projected.dtype == dtype
    assert list(pipe.get_feature_names_out()) == ["kernelcenterer0", "kernelcenterer1"]
    return {
        "simple_copy_dense": projected,
        "simple_copy_labeled": projected,
        "simple_copy_selected": projected,
        "simple_copy_input_after": X,
    }


output = io.run(ROOT, BUILD / "test_transforming_pipeline", capture=True).stdout
actual = io.parse_results(output)
assert set(actual) == {"float32", "float64"}
errors = {}
for dtype, tolerance in [(np.float32, 2e-6), (np.float64, 1e-12)]:
    X = np.array([[2, 3], [4, 9], [6, 3]], dtype=dtype)
    pipe = pipeline.make_pipeline(scalers.StandardScaler(), scalers.MinMaxScaler())
    assert not hasattr(pipe, "n_features_in_")
    pipe[0].fit(X)
    assert not hasattr(pipe[-1], "n_features_in_")
    prefix_only_width = pipe.n_features_in_
    transformed = pipe.fit_transform(X)
    restored = pipe.inverse_transform(transformed)
    assert restored.dtype == dtype
    fresh = pipeline.clone(pipe).set_params(minmaxscaler__feature_range=(-1, 1))
    assert not hasattr(fresh, "n_features_in_")
    fresh.fit(X)
    expected = {
        "restored": restored,
        "new_values": pipe.inverse_transform(np.zeros((2, 2), dtype=dtype)),
        "refit": fresh.inverse_transform(transformed),
        "original": pipe.inverse_transform(transformed),
    }
    expected.update(selected_projection_cases(X))
    expected.update(training_projection_copy_cases(X))
    expected.update(weighted_projection_cases(X))
    expected.update(joint_projection_cases(X))
    expected.update(spline_weight_cases(X))
    expected.update(discretizer_weight_cases(X))
    expected.update(terminal_projection_copy_cases(X))
    expected.update(simple_copy_cases(dtype))
    with config_context(enable_metadata_routing=True):
        first = scalers.StandardScaler().set_transform_request(copy="first_copy")
        last = scalers.StandardScaler().set_transform_request(copy="last_copy")
        forward = pipeline.make_pipeline(
            pipeline.make_pipeline(first, scalers.MinMaxScaler()), last,
        ).fit(X)
        expected["forward_aliases"] = forward.transform(X.copy(), first_copy=False, last_copy=True)
        expected["forward_terminal_only"] = forward.transform(X.copy(), last_copy=False)
        first.set_transform_request(copy=True)
        last.set_transform_request(copy=True)
        expected["forward_shared"] = forward.transform(X.copy(), copy=False)
        expected["forward_input_after"] = X

        outer = scalers.StandardScaler().set_inverse_transform_request(copy="outer_copy")
        inner = scalers.StandardScaler().set_inverse_transform_request(copy="inner_copy")
        nested = pipeline.make_pipeline(
            outer, pipeline.make_pipeline(scalers.MinMaxScaler(), inner),
        )
        nested_output = nested.fit_transform(X)
        expected["inverse_aliases"] = nested.inverse_transform(
            nested_output.copy(), outer_copy=False, inner_copy=True,
        )
        expected["inverse_inner_only"] = nested.inverse_transform(
            nested_output.copy(), inner_copy=False,
        )
        outer.set_inverse_transform_request(copy=True)
        inner.set_inverse_transform_request(copy=True)
        expected["inverse_shared"] = nested.inverse_transform(nested_output.copy(), copy=False)
        expected["inverse_input_after"] = nested_output
    fresh.fit(np.zeros((3, 4), dtype=dtype))
    counts = {
        "prefix_only_width": prefix_only_width,
        "fitted_width": pipe.n_features_in_,
        "refit_width": fresh.n_features_in_,
        "original_width": pipe.n_features_in_,
    }
    case = str(X.dtype)
    assert set(actual[case]) == set(expected) | set(counts)
    for name, value in counts.items():
        assert actual[case][name] == value, (case, name, actual[case][name], value)
    errors[case] = {
        name: io.close(actual[case][name], value, tolerance, tolerance, f"{case} {name}")
        for name, value in expected.items()
    }

(BUILD / "transforming-parity.json").write_text(json.dumps({
    "reference": io.REVISION,
    "source_sha256": hashes,
    "max_abs_errors": errors,
}, indent=2) + "\n")
print("PASS: pinned sklearn forward, inverse, weighted and selected projections and exact input feature counts, Float32 and Float64")
