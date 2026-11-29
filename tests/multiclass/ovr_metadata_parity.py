"""Verify OvR target binarization and routed MultinomialNB weights against sklearn."""

from ast import literal_eval
import inspect
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import re
import subprocess
import sys
import warnings

from joblib import parallel_config
import numpy as np
from sklearn import config_context, multiclass, naive_bayes, pipeline
from sklearn.preprocessing import _data, _label
from sklearn.utils import _metadata_requests
from sklearn.utils import validation
from sklearn.utils._metadata_requests import UnsetMetadataPassedError


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT.parent / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main():
    reference_modules = (
        (multiclass, "sklearn/multiclass.py"),
        (naive_bayes, "sklearn/naive_bayes.py"),
        (_label, "sklearn/preprocessing/_label.py"),
        (_metadata_requests, "sklearn/utils/_metadata_requests.py"),
        (validation, "sklearn/utils/validation.py"),
    )
    if sys.argv[2:] == ["--nested-fit"]:
        reference_modules += (
            (pipeline, "sklearn/pipeline.py"),
            (_data, "sklearn/preprocessing/_data.py"),
        )
    for module, path in reference_modules:
        pinned = subprocess.check_output(
            ["git", "-C", str(REFERENCE), "show", f"{REVISION}:{path}"]
        )
        assert Path(inspect.getfile(module)).read_bytes() == pinned, path

    if sys.argv[2:] == ["--nested-fit"]:
        check_nested_fit(Path(sys.argv[1]).resolve())
        return

    if sys.argv[2:] == ["--target-warnings"]:
        check_target_warnings(Path(sys.argv[1]).resolve())
        return

    if sys.argv[2:] == ["--feature-names"]:
        check_feature_names(Path(sys.argv[1]).resolve())
        return
    if sys.argv[2:] == ["--incremental-feature-names"]:
        check_incremental_feature_names(Path(sys.argv[1]).resolve())
        return

    serialized = sys.argv[2:] == ["--serialized"]
    command = [Path(sys.argv[1]).resolve()]
    if serialized:
        command.append("serialized")
    lines = iter(subprocess.check_output(command, text=True).splitlines())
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
                error = max(error, check_checkpoint(lines, model, X, y))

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
            error = max(error, check_checkpoint(lines, model, X, y))

            child.set_partial_fit_request(sample_weight="batch")
            model.partial_fit(X[2:], y[2:], batch=weights[2:])
            assert next(lines).split() == [dtype.__name__, "incremental-next"]
            error = max(error, check_checkpoint(lines, model, X, y))

            model.partial_fit(X[2:], y[2:])
            assert next(lines).split() == [dtype.__name__, "incremental-unweighted"]
            error = max(error, check_checkpoint(lines, model, X, y))

            y = np.eye(3, dtype=np.int64)[labels]
            model.fit(X, y)
            model.partial_fit(X, y, batch=weights)
            assert next(lines).split() == [dtype.__name__, "incremental-multilabel"]
            error = max(error, check_checkpoint(lines, model, X, y))

            for kind, y in (("binary", 7 + rows % 2), ("single", np.zeros(6, dtype=np.int64))):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
                    model.fit(X, y)
                assert next(lines).split() == [dtype.__name__, kind]
                error = max(error, check_checkpoint(lines, model, X, y))

        assert next(lines) == "string"
        y = np.array(["pear", "apple", "plum"])
        model = multiclass.OneVsRestClassifier(naive_bayes.MultinomialNB()).fit(3 * np.eye(3), y)
        check_binarizer(lines, model.label_binarizer_, y)
    assert next(lines, None) is None
    state = "restored " if serialized else ""
    print(f"PASS: 17 {state}OvR/MultinomialNB target checkpoints match pinned sklearn. Max probability error {error:.3g}.")
    if not serialized:
        check_verbose(Path(sys.argv[1]).resolve())


def check_target_warnings(binary):
    lines = iter(subprocess.check_output([binary], text=True).splitlines())
    rows = np.arange(6)
    X = np.column_stack((rows, (rows * 3) % 5)).astype(np.float64)
    labels = -7 + 5 * (rows % 2)
    indicators = np.column_stack((np.ones_like(rows), np.zeros_like(rows), rows % 2, np.ones_like(rows)))
    model = multiclass.OneVsRestClassifier(naive_bayes.GaussianNB())

    def fit_check(y):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            model.fit(X, y)
        observed = [(next(lines), next(lines)) for _ in range(int(next(lines)))]
        expected = [(warning.category.__name__, str(warning.message)) for warning in recorded]
        assert observed == expected, (observed, expected)

    fit_check(indicators)
    np.testing.assert_array_equal(literal_eval(next(lines)), model.classes_)
    np.testing.assert_array_equal(literal_eval(next(lines)), model.predict(X).ravel())
    probabilities = np.array(literal_eval(next(lines)))
    expected = model.predict_proba(X).ravel()
    np.testing.assert_allclose(probabilities, expected, rtol=1e-12, atol=1e-14)
    fit_check(labels)
    fit_check(np.full((6, 1), -7, dtype=np.int64))
    fit_check(np.full(6, -7.0, dtype=np.float32))
    fit_check(indicators.astype(np.float32))
    fit_check(np.full(6, "é"))
    assert next(lines, None) is None
    print(f"PASS: six GaussianNB OvR warning checkpoints, max probability error {np.max(np.abs(probabilities - expected)):.3g}")


def check_nested_fit(binary):
    rows = np.arange(9)
    X = np.column_stack(((rows % 3) * 2 + rows // 3, rows * 5 % 7)).astype(float)
    y = -7 + 5 * (rows % 3)
    scale = 1.0 + rows % 4
    train = 1.0 + rows
    outer = 9.0 - rows
    lines = iter(subprocess.check_output([binary], text=True).splitlines())

    def compare(expected, *, exact=False):
        observed = np.asarray(literal_eval(next(lines)))
        if exact:
            np.testing.assert_array_equal(observed, expected)
            return 0.0
        np.testing.assert_allclose(observed, expected, rtol=0, atol=2e-12)
        return np.max(np.abs(observed - expected))

    with config_context(enable_metadata_routing=True), parallel_config(backend="threading"):
        child = pipeline.make_pipeline(
            _data.StandardScaler().set_fit_request(sample_weight="scale"),
            naive_bayes.GaussianNB().set_fit_request(sample_weight="train"),
        )
        model = multiclass.OneVsRestClassifier(child, n_jobs=2)
        np.testing.assert_raises(TypeError, model.fit, X, y, scale=scale, typo=train)
        child[-1].set_fit_request(sample_weight=None)
        np.testing.assert_raises(
            UnsetMetadataPassedError, model.fit, X, y, scale=scale, sample_weight=train
        )
        child[-1].set_fit_request(sample_weight="train")
        model.fit(X, y, scale=scale, train=train)
        compare(model.classes_, exact=True)
        compare(model.predict(X), exact=True)
        error = compare(model.predict_proba(X).ravel())
        for estimator in model.estimators_:
            error = max(error, compare(estimator[0].mean_))
            compare(estimator[-1].class_count_, exact=True)

        parent = pipeline.make_pipeline(
            _data.StandardScaler().set_fit_request(sample_weight="outer"), model
        )
        parent.fit(X, y, scale=scale, train=train, outer=outer)
        compare(parent.predict(X), exact=True)
        error = max(error, compare(parent.predict_proba(X).ravel()), compare(parent[0].mean_))
        for estimator in parent[-1].estimators_:
            compare(estimator[-1].class_count_, exact=True)

    assert next(lines, None) is None
    print(f"PASS: direct and parent-routed OvR fits, exact classes, predictions and weighted "
          f"class counts, max error {error:.3g}")


def check_verbose(binary):
    cases = (
        ("multiclass", 0, 2, 3),
        ("multiclass", 1, 1, 3),
        ("multiclass", 49, 2, 3),
        ("multilabel", 50, 2, 3),
        ("single", 1, 1, 1),
        ("binary", 1, 1, 1),
        ("incremental", 50, 2, 0),
        ("failed", 1, 2, 0),
    )
    rows = np.arange(6)
    labels = rows % 3
    X = np.zeros((6, 3))
    X[rows, labels] = 5 + rows
    error = 0.0
    for kind, verbose, jobs, columns in cases:
        native = subprocess.run(
            [binary, kind, str(verbose), str(jobs)], check=True, capture_output=True, text=True,
        )
        y = -7 + 5 * labels
        if kind == "multilabel":
            y = np.eye(3, dtype=np.int64)[labels]
            y[:, 2] = 1
        elif kind == "single":
            y = np.full(6, 3, dtype=np.int64)
        elif kind == "binary":
            y = -7 + 10 * (rows % 2)

        fit_params = {}
        stdout, stderr = io.StringIO(), io.StringIO()
        with config_context(enable_metadata_routing=True), parallel_config(backend="threading"):
            child = naive_bayes.MultinomialNB(alpha=0.5)
            if kind == "multilabel":
                child.set_fit_request(sample_weight=True)
                fit_params["sample_weight"] = [1, 2, 4, 3, 5, 8]
            model = multiclass.OneVsRestClassifier(child, n_jobs=jobs, verbose=verbose)
            with redirect_stdout(stdout), redirect_stderr(stderr), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
                if kind == "incremental":
                    model.partial_fit(X, y, classes=[-7, -2, 3])
                elif kind == "failed":
                    model.set_params(verbose=0).fit(X, y)
                    failing = multiclass.OneVsRestClassifier(child, n_jobs=jobs, verbose=verbose)
                    invalid = X.copy()
                    invalid[0, 0] = -1
                    np.testing.assert_raises_regex(ValueError, "Negative values", failing.fit, invalid, y)
                else:
                    model.fit(X, y, **fit_params)

        native_progress = [
            line for line in native.stdout.splitlines() if line.startswith("[OneVsRestClassifier]")
        ]
        lines = iter(line for line in native.stdout.splitlines() if not line.startswith("[OneVsRestClassifier]"))
        error = max(error, check_checkpoint(lines, model, X, y))
        assert next(lines, None) is None, kind

        expected = [(str(columns), str(columns))] if columns and verbose else []
        completed = r"Done\s+(\d+) out of\s+(\d+).*finished"
        if verbose >= 50:
            assert not native.stderr and not stderr.getvalue(), kind
            native_log, oracle_log = "\n".join(native_progress), stdout.getvalue()
        else:
            assert not native_progress and not stdout.getvalue(), kind
            native_log, oracle_log = native.stderr, stderr.getvalue()
        assert re.findall(completed, native_log) == re.findall(completed, oracle_log) == expected, kind
        if verbose == 0 or kind == "incremental":
            assert not native_log and not oracle_log, kind
        if verbose and jobs == 2 and kind in ("multiclass", "multilabel", "failed"):
            assert "[OneVsRestClassifier] Using 2 worker threads" in native_log, kind

    print(f"PASS: 8 OvR verbose lifecycle cases match pinned sklearn. Max probability error {error:.3g}.")


def check_feature_names(binary):
    import pandas as pd

    lines = iter(subprocess.check_output([binary, "feature-names"], text=True).splitlines())
    rows = np.arange(6)
    labels = rows % 3
    names = ["tokens", "counts", "flags"]
    swapped = ["counts", "tokens", "flags"]
    error = 0.0
    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X = np.zeros((6, 3), dtype=dtype)
            X[rows, labels] = 5 + rows
            X[rows, (labels + 1) % 3] = 1
            table = pd.DataFrame(X, columns=names)
            reordered = pd.DataFrame(X, columns=swapped)
            renamed = pd.DataFrame(X, columns=["tokens", "counts", "other"])
            y = -7 + 5 * labels
            child = naive_bayes.MultinomialNB(alpha=0.5).set_fit_request(sample_weight="training")
            model = multiclass.OneVsRestClassifier(child).fit(table, y, training=[1, 2, 4, 3, 5, 8])
            assert next(lines).split() == [dtype.__name__, "weighted"]
            assert next(lines).split() == model.feature_names_in_.tolist() == names
            error = max(error, check_checkpoint(lines, model, table, y))
            truth = y.copy()
            truth[0] = y[1]
            np.testing.assert_allclose(
                float(next(lines)), model.score(table, truth, sample_weight=[3, 1, 1, 1, 1, 1]),
                rtol=0, atol=1e-14,
            )
            np.testing.assert_raises_regex(ValueError, "feature names", model.predict, reordered)
            np.testing.assert_raises_regex(ValueError, "feature names", model.predict_proba, renamed)
            np.testing.assert_raises_regex(ValueError, "feature names", model.score, reordered, y)

            single = np.zeros_like(y)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Label .* is present in all training examples")
                model.fit(reordered, single)
            assert next(lines).split() == [dtype.__name__, "constant"]
            assert next(lines).split() == model.feature_names_in_.tolist() == swapped
            error = max(error, check_checkpoint(lines, model, reordered, single))
            np.testing.assert_raises_regex(ValueError, "feature names", model.predict, table)

    assert next(lines, None) is None
    print(f"PASS: 4 named OvR/MultinomialNB checkpoints match pinned sklearn. Max probability error {error:.3g}.")


def check_incremental_feature_names(binary):
    import pandas as pd

    lines = iter(subprocess.check_output(
        [binary, "incremental-feature-names"], text=True,
    ).splitlines())
    names = ["tokens", "counts", "flags"]
    rows = np.arange(6)
    labels = rows % 3
    y = -7 + 5 * labels
    weights = [1, 2, 4, 3, 5, 8]
    error = 0.0
    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X = np.zeros((6, 3), dtype=dtype)
            X[rows, labels] = 5 + rows
            X[rows, (labels + 1) % 3] = 1
            table = pd.DataFrame(X, columns=names)
            child = naive_bayes.MultinomialNB(alpha=0.5)
            child.set_partial_fit_request(sample_weight="batch")
            model = multiclass.OneVsRestClassifier(child)
            model.partial_fit(table, y, classes=[3, -2, -7])
            assert next(lines).split() == [dtype.__name__, "named-incremental-first"]
            assert next(lines).split() == names
            assert not hasattr(model, "feature_names_in_")
            assert model.n_features_in_ == table.shape[1]
            error = max(error, check_checkpoint(lines, model, table, y))

            reordered = table[["counts", "tokens", "flags"]]
            renamed = table.rename(columns={"flags": "other"})
            np.testing.assert_raises_regex(ValueError, "feature names", model.partial_fit, reordered, y)
            np.testing.assert_raises_regex(
                ValueError, "feature names", model.partial_fit, renamed, y, batch=weights,
            )
            model.partial_fit(table, y, batch=weights)
            assert next(lines).split() == [dtype.__name__, "named-incremental-weighted"]
            assert next(lines).split() == names
            for component in model.estimators_:
                assert component.feature_names_in_.tolist() == names
                np.testing.assert_array_equal(component.classes_, [0, 1])
            error = max(error, check_checkpoint(lines, model, table, y))

    assert next(lines, None) is None
    print(f"PASS: 4 named incremental OvR/MultinomialNB checkpoints match pinned sklearn. "
          f"Max probability error {error:.3g}.")


def check_checkpoint(lines, model, X, y):
    probabilities = model.predict_proba(X).ravel()
    counts = [count for e in model.estimators_ if hasattr(e, "class_count_") for count in e.class_count_]
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.classes_)
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.predict(X).ravel())
    native = np.fromstring(next(lines), sep=" ")
    np.testing.assert_allclose(native, probabilities, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), counts)
    check_binarizer(lines, model.label_binarizer_, y)
    return np.max(np.abs(native - probabilities))


def check_binarizer(lines, binarizer, y):
    np.testing.assert_array_equal(np.array(next(lines).split(), dtype=y.dtype), binarizer.classes_)
    kind, rows, cols = next(lines).split()
    encoded = binarizer.transform(y)
    assert kind == binarizer.y_type_
    assert (int(rows), int(cols)) == encoded.shape
    np.testing.assert_array_equal(np.fromstring(next(lines), dtype=np.int64, sep=" "), encoded.toarray().ravel())
    np.testing.assert_array_equal(
        np.array(next(lines).split(), dtype=y.dtype), binarizer.inverse_transform(encoded).ravel(),
    )


if __name__ == "__main__":
    main()
