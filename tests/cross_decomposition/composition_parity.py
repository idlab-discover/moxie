"""Compare PLS dense CV/search and labeled projections with pinned scikit-learn.

The locked scikit-learn wheel supplies scoring and validation infrastructure.
"""

import importlib.util
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn import config_context
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io
from named_input_parity import load_reference_with_output
from pls.parity import REFERENCE, REVISION, load_reference, verify_reference


def load_selection_module(name):
    path = f"sklearn/model_selection/_{name}.py"
    assert not subprocess.check_output(
        ["git", "-C", REFERENCE, "status", "--porcelain", "--", path], text=True
    )
    spec = importlib.util.spec_from_file_location(
        f"sklearn.model_selection._moxie_{name}_reference", REFERENCE / path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(dtype, outputs):
    """Reproduce the deterministic data() and targets() composition fixture."""
    row = np.arange(53)[:, None]
    col = np.arange(4)
    latent = np.sin(row * 0.37) * 2.0
    noise = np.sin((row * 31 + col * 17) * 12.9898)
    noise += 0.5 * np.cos((row * 7 + col) * 3.1)
    x = (latent * (col % 3 + 1) + noise * (col + 1) + 5.0 * col).astype(dtype)
    y = np.empty((len(row), outputs or 1), dtype=dtype)
    for target in range(y.shape[1]):
        values = np.full(len(row), 3.0 + target)
        for j in col:
            values += x[:, j].astype(np.float64) * ((j + target) % 4 - 1) * 0.5
        y[:, target] = values + np.cos((row[:, 0] * 13 + target) * 1.7)
    return x, y if outputs else y.ravel()


def check_labeled_projections(records):
    pls = load_reference_with_output()
    for name, outputs in (("PLSRegression", 0), ("PLSCanonical", 2), ("CCA", 2), ("PLSSVD", 2)):
        x, y = fixture(np.float64, outputs)
        options = {"algorithm": "svd"} if name == "PLSCanonical" else {}
        estimator = getattr(pls, name)(n_components=2, **options)
        pipe = make_pipeline(StandardScaler(), estimator.set_output(transform="pandas"))
        train, _ = pipe.fit_transform(x, y)
        inference = pipe.transform(x)
        assert train.columns.tolist() == [f"{name.lower()}{i}" for i in range(2)]
        assert inference.columns.equals(train.columns)
        np.testing.assert_array_equal(train, inference)
        for key in (name, f"{name}Direct", f"{name}Configured"):
            np.testing.assert_allclose(
                records[key], train.to_numpy().ravel(), atol=1e-10, rtol=1e-10, err_msg=key
            )

    x, y = fixture(np.float64, 0)
    # sklearn's intermediate fit_transform returns both blocks, so use the X
    # table explicitly for the downstream selection in the oracle.
    scores, _ = pls.PLSRegression(2).set_output(transform="pandas").fit_transform(x, y)
    columns = make_column_transformer((StandardScaler(), ["plsregression1"]))
    expected = columns.fit_transform(scores).ravel()
    np.testing.assert_allclose(records["Forwarded"], expected, atol=1e-10, rtol=1e-10)
    print(f"PASS pinned labeled projection parity with {REVISION} (twelve projections and named column selection)")


def load_routing_reference():
    pipeline_path = "sklearn/pipeline.py"
    scaler_path = "sklearn/preprocessing/_data.py"
    io.verify_reference([pipeline_path, scaler_path])
    pipeline = io.load_pinned(pipeline_path)
    scaler = io.load_pinned(scaler_path).StandardScaler
    io.pinned_code(pipeline.Pipeline.transform, pipeline_path)
    return pipeline, scaler, load_reference().PLSRegression


def check_routed_projections(records):
    pipeline, scaler, pls = load_routing_reference()

    with config_context(enable_metadata_routing=True):
        for dtype, tolerance in ((np.float32, 2e-6), (np.float64, 1e-10)):
            x, y = fixture(dtype, 0)
            last = pls(2).set_transform_request(copy="pls_copy")
            tail = pipeline.make_pipeline(scaler(), last)
            reference = pipeline.make_pipeline(scaler(), tail).fit(x, y)
            for copy in (False, True):
                query = x.copy()
                projected = reference.transform(query, pls_copy=copy)
                key = f"RoutedPLS_{x.dtype}_{copy}"
                np.testing.assert_allclose(
                    records[key], projected.ravel(), rtol=tolerance, atol=tolerance, err_msg=key,
                )
                np.testing.assert_array_equal(query, x)

            last = load_reference_with_output().PLSRegression(2)
            last.set_output(transform="pandas").set_transform_request(copy="pls_copy")
            inner = scaler().set_transform_request(copy="inner_copy")
            reference = pipeline.make_pipeline(scaler(), pipeline.make_pipeline(inner, last)).fit(x, y)
            query = x.copy()
            table = reference.transform(query, inner_copy=True, pls_copy=False)
            assert table.columns.tolist() == ["plsregression0", "plsregression1"]
            for method in ("Output", "Labeled"):
                key = f"RoutedPLS{method}_{x.dtype}"
                np.testing.assert_allclose(
                    records[key], table.to_numpy().ravel(), rtol=tolerance, atol=tolerance, err_msg=key,
                )
            np.testing.assert_array_equal(query, x)

        x, y = fixture(np.float64, 0)
        last = load_reference_with_output().PLSRegression(2)
        last.set_output(transform="pandas").set_transform_request(copy="pls_copy")
        reference = pipeline.make_pipeline(scaler(), last).fit(x, y)
        table = reference.transform(x, pls_copy=False)
        assert table.columns.tolist() == ["plsregression0", "plsregression1"]
        np.testing.assert_allclose(
            records["RoutedPLSTable"], table.to_numpy().ravel(), rtol=1e-10, atol=1e-10,
        )

    print(f"PASS pinned routed PLS projection parity with {REVISION} (nine projections)")


def check_mutable_projection_prefix(records):
    pipeline, scaler, pls = load_routing_reference()

    class XProjectionPLS(pls):
        def fit_transform(self, X, y=None):
            # The native frozen prefix was prefit on the same scaled X and y.
            # sklearn's paired fit_transform would pass a tuple to the next step.
            return super().fit_transform(X, y)[0]

    x, y = fixture(np.float64, 0)
    with config_context(enable_metadata_routing=True):
        prefix = XProjectionPLS(2).set_transform_request(copy="prefix_copy")
        last = load_reference_with_output().PLSRegression(1)
        last.set_output(transform="pandas").set_transform_request(copy="final_copy")
        first = scaler().set_transform_request(copy="scaler_copy")
        reference = pipeline.make_pipeline(first, pipeline.make_pipeline(prefix, last)).fit(x, y)
        for copy in (False, True):
            query = x.copy()
            table = reference.transform(query, scaler_copy=True, prefix_copy=copy, final_copy=not copy)
            assert table.columns.tolist() == ["plsregression0"]
            for method in ("Table", "Output"):
                key = f"MutablePrefix{method}_{copy}"
                np.testing.assert_allclose(
                    records[key], table.to_numpy().ravel(), rtol=1e-10, atol=1e-10, err_msg=key,
                )
            np.testing.assert_array_equal(query, x)

            # Use the fitted tail directly so PLS receives the caller's array.
            first_query = reference[0].transform(x)
            first_table = reference[-1].transform(first_query, prefix_copy=copy, final_copy=not copy)
            assert first_table.columns.tolist() == ["plsregression0"]
            for method in ("Table", "Output"):
                key = f"FirstPrefix{method}_{copy}"
                np.testing.assert_allclose(
                    records[key], first_table.to_numpy().ravel(), rtol=1e-10, atol=1e-10, err_msg=key,
                )
            np.testing.assert_allclose(
                records[f"FirstPrefixInput_{copy}"], first_query.ravel(), rtol=1e-10, atol=1e-10,
            )
    print(f"PASS pinned mutable PLS prefix parity with {REVISION} (eight projections and two input states)")


def main(runner):
    assert sklearn.__version__ == "1.9.1"
    verify_reference()
    pls = load_reference()
    search = load_selection_module("search")
    search.check_cv = load_selection_module("split").check_cv

    records = defaultdict(list)
    labeled = defaultdict(list)
    for line in subprocess.check_output([runner.resolve()], text=True).splitlines():
        if line.startswith("PASS:"):
            continue
        name, key, *values = line.split()
        if name == "projection":
            [value] = values
            labeled[key].append(float(value))
            continue
        records[name, int(key)].append([float(value) for value in values])

    candidates = [3, 1, 2]
    for dtype, outputs in ((np.float64, 0), (np.float32, 2)):
        x, y = fixture(dtype, outputs)
        reference = search.GridSearchCV(
            pls.PLSRegression(), {"n_components": candidates}, error_score="raise"
        ).fit(x, y)
        folds = np.asarray(records["fold", outputs])
        expected_order = [(count, fold) for count in candidates for fold in range(5)]
        np.testing.assert_array_equal(folds[:, :2], expected_order)
        expected_scores = [
            reference.cv_results_[f"split{fold}_test_score"][candidate]
            for candidate in range(len(candidates))
            for fold in range(5)
        ]
        # Both estimators promote to Float64. Allow for reduction order and
        # platform math library rounding in the deterministic fixture.
        score_tol = 1e-10
        np.testing.assert_allclose(folds[:, 2], expected_scores, rtol=0, atol=score_tol)
        [(best_index, best_score)] = records["winner", outputs]
        assert best_index == reference.best_index_
        np.testing.assert_allclose(best_score, reference.best_score_, rtol=0, atol=score_tol)

        prediction = reference.predict(x)
        actual = np.asarray(records["predict", outputs])
        np.testing.assert_array_equal(actual[:, 0], np.arange(prediction.size))
        np.testing.assert_allclose(actual[:, 1], prediction.ravel(), rtol=1e-10, atol=1e-10)

    print(f"PASS pinned PLS search parity with {REVISION} (two fixtures, 30 fold scores)")
    check_labeled_projections(labeled)
    check_routed_projections(labeled)
    check_mutable_projection_prefix(labeled)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
