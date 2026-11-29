"""Compare weighted production OutputCode fits with pinned scikit-learn."""

import inspect
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context, multiclass, naive_bayes, svm
from sklearn.utils import _metadata_requests
from sklearn.utils._metadata_requests import UnsetMetadataPassedError


REFERENCE = Path(__file__).resolve().parents[3] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def training_data(dtype):
    rows = np.arange(6)
    labels = rows % 3
    X = np.zeros((6, 3), dtype=dtype)
    X[rows, labels] = 2 + rows
    X[rows, (labels + 1) % 3] = 1
    return X, 7 - 5 * labels


def check_checkpoint(lines, model, X, *, rtol, atol, count_classes=False):
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.classes_)
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.code_book_.ravel())
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.predict(X))
    max_error = 0.0
    for component in model.estimators_:
        native = np.fromstring(next(lines), sep=" ")
        if hasattr(component, "y_"):
            np.testing.assert_array_equal(native, [1, component.y_[0]])
            continue
        assert native[0] == 0
        scores = native[1:]
        if count_classes:
            np.testing.assert_array_equal(scores[:2], component.class_count_)
            scores = scores[2:]
        expected = multiclass._predict_binary(component, X)
        np.testing.assert_allclose(scores, expected, rtol=rtol, atol=atol)
        max_error = max(max_error, float(np.max(np.abs(scores - expected))))
    return max_error


def check_multinomial(lines, dtype):
    X, y = training_data(dtype)
    weights = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    child = naive_bayes.MultinomialNB(alpha=0.5)
    model = multiclass.OutputCodeClassifier(child, random_state=42)
    np.testing.assert_raises(UnsetMetadataPassedError, model.fit, X, y, sample_weight=weights)
    child.set_fit_request(sample_weight=False)
    np.testing.assert_raises(TypeError, model.fit, X, y, sample_weight=weights)
    child.set_fit_request(sample_weight=True)
    model.fit(X, y, sample_weight=weights)

    def compare(name, fitted):
        assert next(lines).split() == [dtype.__name__, name]
        # Both implementations accumulate these multinomial statistics in Float64.
        return check_checkpoint(lines, fitted, X, rtol=1e-12, atol=1e-14, count_classes=True)

    error = compare("requested", model)
    rng = np.random.RandomState(42)
    child.set_fit_request(sample_weight="training")
    stream_model = multiclass.OutputCodeClassifier(child, random_state=rng)
    np.testing.assert_raises(TypeError, stream_model.fit, X, y, sample_weight=weights)
    stream_model.fit(X, y, training=weights)
    error = max(error, compare("aliased", stream_model))
    np.testing.assert_raises(TypeError, stream_model.fit, X, y, training=weights, unexpected=[1.0])

    # sklearn draws a new codebook even when the child rejects its weights.
    # Moxie advances the stream too and preserves its earlier fitted state.
    invalid = multiclass.OutputCodeClassifier(child, random_state=rng)
    np.testing.assert_raises(ValueError, invalid.fit, X, y, training=[1.0])
    error = max(error, compare("rollback", stream_model))
    assert float(next(lines)) == rng.uniform()
    stream_model.fit(X, y)
    error = max(error, compare("empty", stream_model))
    model.fit(X, np.zeros(len(y), dtype=np.int64), training=[1.0])
    return max(error, compare("constant", model))


def check_svc(lines):
    X, y = training_data(np.float64)
    kernel = X @ X.T
    weights = np.zeros(12)[::-2]
    weights[:] = np.arange(1, 7)
    child = svm.SVC(kernel="precomputed", C=0.02, tol=1e-9)
    child.set_fit_request(sample_weight=True)
    model = multiclass.OutputCodeClassifier(child, random_state=42)
    # The pinned libsvm binding requires contiguous weights.
    with np.testing.assert_raises_regex(ValueError, "not C-contiguous"):
        model.fit(kernel, y, sample_weight=weights)
    model.fit(kernel, y, sample_weight=weights.copy())
    assert next(lines) == "float64 svc-precomputed"
    # These tolerances cover solver rounding, as in the SVC family checks.
    error = check_checkpoint(lines, model, kernel, rtol=3e-5, atol=3e-6)
    unweighted = multiclass.OutputCodeClassifier(child, random_state=42).fit(kernel, y)
    assert any(
        not np.allclose(weighted.decision_function(kernel), plain.decision_function(kernel))
        for weighted, plain in zip(model.estimators_, unweighted.estimators_, strict=True)
        if not hasattr(weighted, "y_")
    )
    return error


def main():
    for module, path in (
        (multiclass, "sklearn/multiclass.py"),
        (naive_bayes, "sklearn/naive_bayes.py"),
        (svm._classes, "sklearn/svm/_classes.py"),
        (_metadata_requests, "sklearn/utils/_metadata_requests.py"),
    ):
        source = subprocess.check_output(["git", "-C", str(REFERENCE), "show", f"{REVISION}:{path}"])
        assert Path(inspect.getfile(module)).read_bytes() == source, path
    lines = iter(subprocess.check_output([Path(sys.argv[1]).resolve()], text=True).splitlines())
    with config_context(enable_metadata_routing=True):
        nb_error = max(check_multinomial(lines, dtype) for dtype in (np.float32, np.float64))
        svc_error = check_svc(lines)
    assert next(lines, None) is None
    print("PASS: 11 production OutputCode metadata checkpoints match pinned sklearn.")
    print(f"Max errors: MultinomialNB probability {nb_error:.3g}, precomputed SVC margin {svc_error:.3g}.")


if __name__ == "__main__":
    main()
