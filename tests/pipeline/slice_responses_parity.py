"""Compare borrowed Pipeline slice responses with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def probability_availability():
    pipe = make_pipeline(StandardScaler(), StandardScaler(), SVC(probability=False))
    nested = Pipeline([("first", pipe[0]), ("tail", pipe[1:])])
    views = (
        nested[:], nested[-1:], pipe[:], pipe[1:], pipe[-1:],
        nested[:-1], pipe[:-1], nested[:0], pipe[:0],
    )
    flags = []
    for enabled in (False, True, False):
        pipe[-1].set_params(probability=enabled)
        flags.append([hasattr(view, "predict_proba") for view in views])
    return flags


def main(binary):
    sources = {
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
        LogisticRegression: "sklearn/linear_model/_logistic.py",
        LocalOutlierFactor: "sklearn/neighbors/_lof.py",
        SVC: "sklearn/svm/_classes.py",
    }
    svm_base = "sklearn/svm/_base.py"
    io.verify_reference([*sources.values(), svm_base])
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes()
    assert Path(getfile(SVC._check_proba)).read_bytes() == (io.REFERENCE / svm_base).read_bytes()

    X = np.array([[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3],
                  [4, 2], [5, 3], [6, 2], [0, 9]], dtype=np.float64)
    query = np.array([[-4, -2], [5, 2], [0, 18]], dtype=np.float64)
    y = np.array([-2] * 4 + [7] * 5, dtype=np.int64)
    classifier = make_pipeline(
        StandardScaler(), StandardScaler(with_mean=False), LogisticRegression(tol=1e-10)
    )
    for view in (classifier[:0], classifier[:-1], classifier[-1:]):
        assert not hasattr(view, "classes_")
    classifier.fit(X, y)
    first = classifier[0].transform(query)
    prepared = classifier[1].transform(first)
    nested = Pipeline([("first", classifier[0]), ("tail", classifier[1:])])
    expected_classifier = {
        "full_log": classifier[:].predict_log_proba(query),
        "full_decision": classifier[:].decision_function(query),
        "immediate_log": nested[:].predict_log_proba(query),
        "immediate_decision": nested[-1:].decision_function(first),
        "flat_tail_log": classifier[1:].predict_log_proba(first),
        "leaf_decision": classifier[-1:].decision_function(prepared),
    }
    class_tail = classifier[1:]
    last = classifier[-1:]
    immediate = nested[:]
    expected_classes = {
        "flat_full": classifier[:].classes_.copy(),
        "immediate_full": immediate.classes_.copy(),
        "immediate_tail": nested[-1:].classes_.copy(),
        "flat_tail": class_tail.classes_.copy(),
        "flat_leaf": last.classes_.copy(),
    }
    classifier.fit(X, np.array([13] * 4 + [3] * 5, dtype=np.int64))
    expected_classes.update(
        refitted_immediate=immediate.classes_,
        refitted_tail=class_tail.classes_,
        refitted_leaf=last.classes_,
    )

    outlier = make_pipeline(
        StandardScaler(), StandardScaler(with_mean=False),
        LocalOutlierFactor(n_neighbors=2, novelty=True),
    ).fit(X)
    first = outlier[0].transform(query)
    prepared = outlier[1].transform(first)
    tail = outlier[1:]
    nested = Pipeline([("first", outlier[0]), ("tail", tail)])
    expected_outlier = {
        "full": outlier[:].score_samples(query),
        "tail": tail.score_samples(first),
        "leaf": outlier[-1:].score_samples(prepared),
        "immediate": nested[:].score_samples(query),
    }
    outlier.fit(X + 2)
    expected_outlier["refitted_tail"] = tail.score_samples(outlier[0].transform(query))

    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)
    assert actual.keys() == {"classifier", "outlier", "classes", "probability_availability"}
    assert actual["probability_availability"].keys() == {"flags"}
    np.testing.assert_array_equal(actual["probability_availability"]["flags"], probability_availability())
    print("PASS: slice probability availability matches sklearn across configuration changes")
    assert actual["classes"].keys() == expected_classes.keys()
    for key, value in expected_classes.items():
        np.testing.assert_array_equal(actual["classes"][key], value, err_msg=key)
    print("PASS: immediate and flat slices preserve class order before and after refit")
    for name, expected, atol in (
        ("classifier", expected_classifier, 1e-7),
        ("outlier", expected_outlier, 1e-12),
    ):
        assert actual[name].keys() == expected.keys()
        error = max(
            io.close(actual[name][key], value, 0, atol, key)
            for key, value in expected.items()
        )
        print(f"PASS: {name} slice responses, maximum absolute error {error:.3g}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
         ROOT / "builds/tests/pipeline/test_pipeline_slice_responses")
