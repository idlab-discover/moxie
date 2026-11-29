"""Compare weighted and named production OutputCode fits with pinned scikit-learn."""

import argparse
from ast import literal_eval
import inspect
from pathlib import Path
import subprocess
import warnings

import numpy as np
from sklearn import config_context, multiclass, naive_bayes, pipeline, svm
from sklearn.exceptions import DataConversionWarning
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import _data as preprocessing_data
from sklearn.utils import _metadata_requests, validation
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
            np.testing.assert_array_equal(component.classes_, [0, 1])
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


def check_feature_names(binary, mode):
    import pandas as pd

    lines = iter(subprocess.check_output([binary, mode], text=True).splitlines())
    names = ["tokens", "counts", "flags"]
    swapped = ["counts", "tokens", "flags"]
    error = 0.0
    for dtype in (np.float32, np.float64):
        X, y = training_data(dtype)
        table = pd.DataFrame(X, columns=names)
        reordered = pd.DataFrame(X, columns=swapped)
        renamed = pd.DataFrame(X, columns=["tokens", "counts", "other"])
        child = naive_bayes.MultinomialNB(alpha=0.5).set_fit_request(sample_weight="training")
        rng = np.random.RandomState(42)
        model = multiclass.OutputCodeClassifier(child, random_state=rng)
        model.fit(table, y, training=[1.0, 2.0, 4.0, 3.0, 5.0, 8.0])
        assert next(lines).split() == [dtype.__name__, "named-weighted"]
        assert next(lines).split() == model.feature_names_in_.tolist() == names
        assert model.n_features_in_ == 3
        # Both implementations accumulate the sampled NB statistics in Float64.
        comparison = dict(rtol=1e-12, atol=1e-14, count_classes=True)
        error = max(error, check_checkpoint(lines, model, table, **comparison))
        truth = y.copy()
        truth[0] = y[1]
        np.testing.assert_allclose(
            float(next(lines)), model.score(table, truth, sample_weight=np.arange(1, 7)),
            rtol=1e-15, atol=0,
        )
        assert float(next(lines)) == rng.uniform()
        np.testing.assert_raises_regex(ValueError, "feature names", model.predict, reordered)
        np.testing.assert_raises_regex(ValueError, "feature names", model.score, renamed, y)

        model.set_params(random_state=42).fit(reordered, y)
        assert next(lines).split() == [dtype.__name__, "named-refit"]
        assert next(lines).split() == model.feature_names_in_.tolist() == swapped
        np.testing.assert_raises_regex(ValueError, "feature names", model.predict, table)
        error = max(error, check_checkpoint(lines, model, reordered, **comparison))
        model.fit(X, y)
        assert not hasattr(model, "feature_names_in_")

        constant = multiclass.OutputCodeClassifier(child, random_state=rng).fit(table, np.zeros_like(y))
        assert constant.feature_names_in_.tolist() == names
        np.testing.assert_raises_regex(ValueError, "feature names", constant.predict, reordered)
        assert next(lines).split() == [dtype.__name__, "named-constant"]
        error = max(error, check_checkpoint(lines, constant, table, **comparison))

    assert next(lines, None) is None
    print(f"PASS: 6 {mode} OutputCode/MultinomialNB checkpoints match pinned sklearn. Max probability error {error:.3g}.")


def check_nested_fit(binary):
    rows = np.arange(9)
    X = np.column_stack(((rows % 3) * 2 + rows // 3, (rows * 5) % 7)).astype(float)
    y = -7 + 5 * (rows % 3)
    scale = 1 + rows % 4
    train = rows + 1
    outer = 9 - rows
    component = pipeline.make_pipeline(
        StandardScaler().set_fit_request(sample_weight="scale"),
        naive_bayes.GaussianNB().set_fit_request(sample_weight="train"),
    )
    lines = iter(subprocess.check_output([binary], text=True).splitlines())
    max_error = 0.0
    constants = 0

    def read():
        return literal_eval(next(lines))

    def compare(actual, expected):
        nonlocal max_error
        # Both implementations compute these Float64 statistics and probabilities.
        np.testing.assert_allclose(actual, np.ravel(expected), rtol=1e-12, atol=1e-14)
        max_error = max(max_error, float(np.max(np.abs(actual - np.ravel(expected)))))

    def checkpoint(fitted, features):
        nonlocal constants
        np.testing.assert_array_equal(read(), fitted.classes_)
        np.testing.assert_array_equal(read(), fitted.code_book_.ravel())
        np.testing.assert_array_equal(read(), fitted.predict(features))
        for child in fitted.estimators_:
            if hasattr(child, "y_"):
                np.testing.assert_array_equal(read(), child.y_)
                constants += 1
                continue
            np.testing.assert_array_equal(read(), child.classes_)
            compare(read(), child[0].mean_)
            np.testing.assert_array_equal(read(), child[-1].class_count_)
            compare(read(), child.predict_proba(features))

    rng = np.random.RandomState(42)
    model = multiclass.OutputCodeClassifier(component, random_state=rng)
    np.testing.assert_raises(TypeError, model.fit, X, y, scale=scale, typo=train)
    model.fit(X, y, scale=scale, train=train)
    checkpoint(model, X)
    invalid = multiclass.OutputCodeClassifier(component, random_state=rng)
    np.testing.assert_raises(ValueError, invalid.fit, X, y, scale=scale, train=X)
    assert read() == rng.uniform()

    parent = pipeline.make_pipeline(
        StandardScaler().set_fit_request(sample_weight="outer"),
        multiclass.OutputCodeClassifier(component, random_state=42),
    ).fit(X, y, scale=scale, train=train, outer=outer)
    np.testing.assert_array_equal(read(), parent.predict(X))
    compare(read(), parent[0].mean_)
    checkpoint(parent[-1], parent[0].transform(X))
    assert constants == 2
    assert next(lines, None) is None
    print(f"PASS: 2 nested OutputCode/GaussianNB fits match pinned sklearn. Max error {max_error:.3g}.")


def check_target_warnings(binary):
    lines = iter(subprocess.check_output([binary, "target-warnings"], text=True).splitlines())
    max_error = 0.0
    for dtype in (np.float32, np.float64):
        X, y = training_data(dtype)
        model = multiclass.OutputCodeClassifier(naive_bayes.MultinomialNB(alpha=0.5), random_state=42)
        for target, count in ((y.reshape(-1, 1), 1), (y, 0)):
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                model.fit(X, target)
            assert len(recorded) == count == int(next(lines))
            for warning in recorded:
                assert warning.category is DataConversionWarning
                assert next(lines) == warning.category.__name__
                assert next(lines) == str(warning.message)
            # Multinomial statistics and probabilities are Float64 in both implementations.
            error = check_checkpoint(lines, model, X, rtol=1e-12, atol=1e-14, count_classes=True)
            max_error = max(max_error, error)
    assert next(lines, None) is None
    print(f"PASS: 4 OutputCode/MultinomialNB target-warning checkpoints match pinned sklearn. Max probability error {max_error:.3g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--feature-names", dest="mode", action="store_const", const="feature-names")
    group.add_argument("--serialized-feature-names", dest="mode", action="store_const", const="serialized-feature-names")
    group.add_argument("--nested-fit", action="store_true")
    group.add_argument("--target-warnings", action="store_true")
    args = parser.parse_args()
    for module, path in (
        (multiclass, "sklearn/multiclass.py"),
        (pipeline, "sklearn/pipeline.py"),
        (preprocessing_data, "sklearn/preprocessing/_data.py"),
        (naive_bayes, "sklearn/naive_bayes.py"),
        (svm._classes, "sklearn/svm/_classes.py"),
        (_metadata_requests, "sklearn/utils/_metadata_requests.py"),
        (validation, "sklearn/utils/validation.py"),
    ):
        source = subprocess.check_output(["git", "-C", str(REFERENCE), "show", f"{REVISION}:{path}"])
        assert Path(inspect.getfile(module)).read_bytes() == source, path
    with config_context(enable_metadata_routing=True):
        if args.target_warnings:
            check_target_warnings(args.binary.resolve())
            return
        if args.nested_fit:
            check_nested_fit(args.binary.resolve())
            return
        if args.mode:
            check_feature_names(args.binary.resolve(), args.mode)
            return
        lines = iter(subprocess.check_output([args.binary.resolve()], text=True).splitlines())
        nb_error = max(check_multinomial(lines, dtype) for dtype in (np.float32, np.float64))
        svc_error = check_svc(lines)
    assert next(lines, None) is None
    print("PASS: 11 production OutputCode metadata checkpoints match pinned sklearn.")
    print(f"Max errors: MultinomialNB probability {nb_error:.3g}, precomputed SVC margin {svc_error:.3g}.")


if __name__ == "__main__":
    main()
