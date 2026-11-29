"""Verify routed MultinomialNB weights in OvR against pinned scikit-learn."""

import inspect
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn import config_context, multiclass, naive_bayes
from sklearn.utils import _metadata_requests
from sklearn.utils._metadata_requests import UnsetMetadataPassedError


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT.parent / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main():
    for module, path in (
        (multiclass, "sklearn/multiclass.py"),
        (naive_bayes, "sklearn/naive_bayes.py"),
        (_metadata_requests, "sklearn/utils/_metadata_requests.py"),
    ):
        pinned = subprocess.check_output(
            ["git", "-C", str(REFERENCE), "show", f"{REVISION}:{path}"]
        )
        assert Path(inspect.getfile(module)).read_bytes() == pinned, path

    lines = iter(subprocess.check_output(
        [Path(sys.argv[1]).resolve()], text=True,
    ).splitlines())
    classes = np.array([-7, -2, 3])
    rows = np.arange(6)
    labels = rows % 3
    indicators = np.eye(3, dtype=np.int64)[labels]
    indicators[:, 2] = 1
    weights = np.array([1, 2, 4, 3, 5, 8], dtype=np.float64)
    error = 0.0

    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X = np.zeros((6, 3), dtype=dtype)
            X[rows, labels] = 5 + rows
            X[rows, (labels + 1) % 3] = 1
            for kind, y in (("multiclass", classes[labels]), ("multilabel", indicators)):
                assert next(lines).split() == [dtype.__name__, kind]
                child = naive_bayes.MultinomialNB(alpha=0.5)
                model = multiclass.OneVsRestClassifier(child)
                if kind == "multiclass":
                    np.testing.assert_raises(UnsetMetadataPassedError, model.fit, X, y, sample_weight=weights)
                    child.set_fit_request(sample_weight=False)
                    np.testing.assert_raises(TypeError, model.fit, X, y, sample_weight=weights)
                child.set_fit_request(sample_weight="training")
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
                    model.fit(X, y, training=weights)
                error = max(error, check_checkpoint(lines, model, X))

            y = classes[labels]
            child = naive_bayes.MultinomialNB(alpha=0.5).set_fit_request(sample_weight="training")
            model = multiclass.OneVsRestClassifier(child, n_jobs=2)
            np.testing.assert_raises(
                UnsetMetadataPassedError, model.partial_fit, X[:2], y[:2],
                classes=classes[::-1], sample_weight=weights[:2],
            )
            child.set_partial_fit_request(sample_weight=False)
            np.testing.assert_raises(
                TypeError, model.partial_fit, X[:2], y[:2],
                classes=classes[::-1], sample_weight=weights[:2],
            )
            child.set_partial_fit_request(sample_weight=True)
            model.partial_fit(X[:2], y[:2], classes=classes[::-1], sample_weight=weights[:2])
            assert next(lines).split() == [dtype.__name__, "incremental-first"]
            error = max(error, check_checkpoint(lines, model, X))

            child.set_partial_fit_request(sample_weight="batch")
            model.partial_fit(X[2:], y[2:], batch=weights[2:])
            assert next(lines).split() == [dtype.__name__, "incremental-next"]
            error = max(error, check_checkpoint(lines, model, X))

            model.partial_fit(X[2:], y[2:])
            assert next(lines).split() == [dtype.__name__, "incremental-unweighted"]
            error = max(error, check_checkpoint(lines, model, X))

            model.fit(X, np.eye(3, dtype=np.int64)[labels])
            model.partial_fit(X, np.eye(3, dtype=np.int64)[labels], batch=weights)
            assert next(lines).split() == [dtype.__name__, "incremental-multilabel"]
            error = max(error, check_checkpoint(lines, model, X))
    assert next(lines, None) is None
    print(f"PASS: 12 OvR/MultinomialNB metadata checkpoints match pinned sklearn. Max probability error {error:.3g}.")


def check_checkpoint(lines, model, X):
    probabilities = model.predict_proba(X).ravel()
    counts = np.concatenate([
        e.class_count_ for e in model.estimators_ if hasattr(e, "class_count_")
    ])
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.classes_)
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.predict(X).ravel())
    native = np.fromstring(next(lines), sep=" ")
    np.testing.assert_allclose(native, probabilities, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), counts)
    return np.max(np.abs(native - probabilities))


if __name__ == "__main__":
    main()
