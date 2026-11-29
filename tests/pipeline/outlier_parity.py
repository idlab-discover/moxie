"""Compare native Pipeline outlier training labels against pinned scikit-learn."""
from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn import config_context
from sklearn.base import OutlierMixin, clone
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main(binary):
    sources = {
        OutlierMixin: "sklearn/base.py",
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        LocalOutlierFactor: "sklearn/neighbors/_lof.py",
        OneClassSVM: "sklearn/svm/_classes.py",
    }
    io.verify_reference(sources.values())
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert set(actual) == {"lof32", "lof64", "one_class_svm", "lof_decision32", "lof_decision64"}
    X = np.array(
        [[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3], [4, 2], [5, 3], [6, 2], [0, 9]],
        dtype=np.float64,
    )
    query = np.array([[-4, -2], [5, 2], [0, 18]], dtype=np.float64)

    for name, dtype, tolerance in (("lof32", np.float32, 2e-6), ("lof64", np.float64, 1e-12)):
        train = X.astype(dtype)
        pipe = make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=2))
        native = actual[name]
        np.testing.assert_array_equal(native["labels"], pipe.fit_predict(train))
        refit = clone(pipe).set_params(
            localoutlierfactor__n_neighbors=4, localoutlierfactor__contamination=0.35,
        )
        np.testing.assert_array_equal(
            native["refitted_labels"], refit.fit_predict(train, np.zeros(len(train))),
        )
        np.testing.assert_array_equal(native["refit_same_instance"], refit.fit_predict(train))
        error = io.close(
            native["original_scores"], pipe[-1].negative_outlier_factor_, 0, tolerance, name,
        )
        novelty = clone(pipe).set_params(localoutlierfactor__novelty=True)
        assert not hasattr(novelty, "fit_predict")
        assert not hasattr(novelty[0], "n_features_in_")
        print(f"PASS: {name} labels and refits match exactly, max training score error {error:.3g}")

        with config_context(enable_metadata_routing=True):
            query_typed = query.astype(dtype)
            direct = make_pipeline(
                StandardScaler().set_transform_request(copy="inner_copy"),
                LocalOutlierFactor(n_neighbors=2, novelty=True),
            ).fit(train)
            nested = make_pipeline(StandardScaler(), clone(direct)).fit(train)
            expected = {
                "direct": direct.decision_function(query_typed.copy(), inner_copy=False),
                "nested": nested.decision_function(query_typed.copy(), inner_copy=False),
                "empty_metadata": nested.decision_function(query_typed),
            }
            with np.testing.assert_raises(TypeError):
                nested.decision_function(query_typed[:, :1], unknown=False)
            nested[-1][0].set_transform_request(copy=None)
            with np.testing.assert_raises(UnsetMetadataPassedError):
                nested.decision_function(query_typed, copy=False)
        scores = actual["lof_decision" + name.removeprefix("lof")]
        assert set(scores) == {*expected, "query_after"}
        np.testing.assert_array_equal(scores["query_after"], query_typed)
        errors = [
            io.close(scores[key], target, 0, tolerance, f"{name} decision {key}")
            for key, target in expected.items()
        ]
        print(f"PASS: {name} routed decision values, max error {max(errors):.3g}")

    svm = make_pipeline(
        StandardScaler(),
        make_pipeline(StandardScaler(), OneClassSVM(nu=0.6)),
    )
    np.testing.assert_array_equal(actual["one_class_svm"]["labels"], svm.fit_predict(X))
    np.testing.assert_array_equal(actual["one_class_svm"]["prediction"], svm.predict(query))
    print("PASS: nested OneClassSVM training labels and query predictions match exactly")


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "builds/tests/pipeline/test_pipeline_outliers"
    main(binary)
