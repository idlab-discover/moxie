"""Compare weighted OvO production batch and incremental fits with pinned sklearn."""

from ast import literal_eval
from copy import deepcopy
import inspect
from pathlib import Path
import subprocess
import sys
from warnings import catch_warnings, simplefilter

import numpy as np
from sklearn import config_context, isotonic, multiclass, naive_bayes, pipeline, preprocessing, svm
from sklearn.exceptions import DataConversionWarning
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


def check_checkpoint(lines, model, X, *, rtol=1e-12, atol=1e-14):
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.classes_)
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), model.predict(X))
    native = np.fromstring(next(lines), sep=" ")
    oracle = model.decision_function(X).ravel()
    np.testing.assert_allclose(native, oracle, rtol=rtol, atol=atol)
    return float(np.max(np.abs(native - oracle)))


def main():
    for module, path in (
        (isotonic, "sklearn/isotonic.py"),
        (multiclass, "sklearn/multiclass.py"),
        (naive_bayes, "sklearn/naive_bayes.py"),
        (svm._classes, "sklearn/svm/_classes.py"),
        (_metadata_requests, "sklearn/utils/_metadata_requests.py"),
        (validation, "sklearn/utils/validation.py"),
    ):
        source = subprocess.check_output(
            ["git", "-C", str(REFERENCE), "show", f"{REVISION}:{path}"]
        )
        assert Path(inspect.getfile(module)).read_bytes() == source, path
    binary = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--nested-fit"]:
        check_nested_fit(binary)
        return
    if sys.argv[2:] == ["--serialized"]:
        check_serialized(binary)
        return
    if sys.argv[2:] == ["--feature-names"]:
        check_feature_names(binary)
        return
    if sys.argv[2:] == ["--incremental-feature-names"]:
        check_incremental_feature_names(binary)
        return
    if sys.argv[2:] == ["--target-warnings"]:
        check_target_warnings(binary)
        return
    lines = iter(subprocess.check_output(
        [binary], text=True,
    ).splitlines())
    weights = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    nb_error = 0.0

    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X, y = training_data(dtype)
            child = naive_bayes.MultinomialNB(alpha=0.5)
            model = multiclass.OneVsOneClassifier(child)
            np.testing.assert_raises(
                UnsetMetadataPassedError, model.fit, X, y, sample_weight=weights,
            )
            child.set_fit_request(sample_weight=False)
            np.testing.assert_raises(TypeError, model.fit, X, y, sample_weight=weights)
            child.set_fit_request(sample_weight=True)
            assert next(lines).split() == [dtype.__name__, "requested"]
            model.fit(X, y, sample_weight=weights)
            nb_error = max(nb_error, check_nb_checkpoint(lines, model, X))

            child.set_fit_request(sample_weight="training")
            np.testing.assert_raises(TypeError, model.fit, X, y, sample_weight=weights)
            assert next(lines).split() == [dtype.__name__, "aliased"]
            model.fit(X, y, training=weights)
            nb_error = max(nb_error, check_nb_checkpoint(lines, model, X))
            np.testing.assert_raises(TypeError, model.fit, X, y, training=weights, unexpected=weights)
            np.testing.assert_raises(ValueError, model.fit, X, y, training=[1.0])

            for name, metadata in (("pair-sized", {"training": [1.0, 2.0, 4.0, 8.0]}), ("empty", {})):
                assert next(lines).split() == [dtype.__name__, name]
                model.fit(X, y, **metadata)
                nb_error = max(nb_error, check_nb_checkpoint(lines, model, X))

        incremental_error = max(
            check_incremental(lines, dtype, weights) for dtype in (np.float32, np.float64)
        )

        X, y = training_data(np.float64)
        kernel = X @ X.T
        storage = np.zeros(12)
        strided_weights = storage[::-2]
        strided_weights[:] = np.arange(1, 7)
        child = svm.SVC(kernel="precomputed", C=0.02, tol=1e-9)
        model = multiclass.OneVsOneClassifier(child.set_fit_request(sample_weight=True))
        assert next(lines).split() == ["float64", "svc-precomputed"]
        model.fit(kernel, y, sample_weight=strided_weights)
        # Use the SVC family tolerance for solver and floating-point differences.
        svc_error = check_checkpoint(lines, model, kernel, rtol=3e-5, atol=3e-6)
        np.testing.assert_array_equal(
            np.fromstring(next(lines), sep=" "), np.concatenate(model.pairwise_indices_),
        )
        unweighted = multiclass.OneVsOneClassifier(child).fit(kernel, y)
        assert not np.allclose(model.decision_function(kernel), unweighted.decision_function(kernel))

        X = np.arange(6, dtype=np.float32).reshape(-1, 1)
        child = isotonic.IsotonicRegression(out_of_bounds="clip")
        model = multiclass.OneVsOneClassifier(child.set_fit_request(sample_weight=True))
        assert next(lines).split() == ["float32", "isotonic"]
        model.fit(X, y, sample_weight=np.arange(1, 7, dtype=np.float32))
        # Float32 fitted thresholds can differ by rounding in weighted means.
        isotonic_error = check_checkpoint(lines, model, X, rtol=1e-6, atol=1e-7)
        unweighted = multiclass.OneVsOneClassifier(child).fit(X, y)
        assert not np.allclose(model.decision_function(X), unweighted.decision_function(X))

    assert next(lines, None) is None
    print("PASS: 20 OvO metadata checkpoints match pinned sklearn.")
    print(f"Max decision errors: MultinomialNB {nb_error:.3g}, SVC {svc_error:.3g}, "
          f"IsotonicRegression {isotonic_error:.3g}, incremental MultinomialNB "
          f"{incremental_error:.3g}.")


def check_nested_fit(binary):
    for module, path in (
        (pipeline, "sklearn/pipeline.py"),
        (preprocessing._data, "sklearn/preprocessing/_data.py"),
    ):
        source = subprocess.check_output(
            ["git", "-C", str(REFERENCE), "show", f"{REVISION}:{path}"]
        )
        assert Path(inspect.getfile(module)).read_bytes() == source, path

    lines = iter(map(literal_eval, subprocess.check_output([binary], text=True).splitlines()))
    i = np.arange(9)
    X = np.column_stack((i % 3 * 2 + i // 3, i * 5 % 7)).astype(np.float64)
    y = -7 + 5 * (i % 3)
    training = np.empty(17)[::-2]
    training[:] = i + 1
    metadata = {"scale": 1 + i % 4, "train": training}

    def component_pipeline():
        return pipeline.make_pipeline(
            preprocessing.StandardScaler().set_fit_request(sample_weight="scale"),
            naive_bayes.GaussianNB().set_fit_request(sample_weight="train"),
        )

    def check_close(expected):
        actual = np.asarray(next(lines))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        return float(np.max(np.abs(actual - expected)))

    def check(model, features):
        np.testing.assert_array_equal(next(lines), model.classes_)
        np.testing.assert_array_equal(next(lines), model.predict(features))
        errors = [check_close(model.decision_function(features).ravel())]
        for child in model.estimators_:
            np.testing.assert_array_equal(child.classes_, [0, 1])
            errors.append(check_close(child[0].mean_))
            np.testing.assert_array_equal(next(lines), child[1].class_count_)
        return max(errors)

    with config_context(enable_metadata_routing=True):
        invalid = component_pipeline()
        model = multiclass.OneVsOneClassifier(invalid)
        np.testing.assert_raises(TypeError, model.fit, X, y, scale=metadata["scale"], typo=training)
        invalid[-1].set_fit_request(sample_weight=None)
        np.testing.assert_raises(
            UnsetMetadataPassedError, model.fit, X, y,
            scale=metadata["scale"], sample_weight=training,
        )
        np.testing.assert_raises(
            ValueError, multiclass.OneVsOneClassifier(component_pipeline()).fit, X, y,
            scale=metadata["scale"], train=X,
        )

        model = multiclass.OneVsOneClassifier(component_pipeline()).fit(X, y, **metadata)
        errors = [check(model, X)]
        parent = pipeline.make_pipeline(
            preprocessing.StandardScaler().set_fit_request(sample_weight="outer"),
            multiclass.OneVsOneClassifier(component_pipeline()),
        ).fit(X, y, outer=9 - i, **metadata)
        errors.append(check_close(parent[0].mean_))
        errors.append(check(parent[1], parent[0].transform(X)))
        model.fit(X, y, scale=metadata["scale"], train=np.arange(2, 8))
        errors.append(check(model, X))

    assert next(lines, None) is None
    print(f"PASS: 3 nested OvO checkpoints match pinned sklearn. Max error {max(errors):.3g}.")


def check_incremental(lines, dtype, weights):
    X, y = training_data(dtype)
    child = naive_bayes.MultinomialNB(alpha=0.5).set_fit_request(sample_weight=True)
    model = multiclass.OneVsOneClassifier(child)
    first = [0, 3]
    classes = [7, -3, 2]
    np.testing.assert_raises(
        UnsetMetadataPassedError, model.partial_fit, X[first], y[first],
        classes=classes, sample_weight=[3.0, 5.0],
    )
    child.set_partial_fit_request(sample_weight=False)
    np.testing.assert_raises(
        TypeError, model.partial_fit, X[first], y[first],
        classes=classes, sample_weight=[3.0, 5.0],
    )
    child.set_partial_fit_request(sample_weight=True)
    model.partial_fit(X[first], y[first], classes=classes, sample_weight=[3.0, 5.0])
    assert next(lines).split() == [dtype.__name__, "incremental-first"]
    for component in model.estimators_:
        expected = [1, *component.class_count_] if hasattr(component, "class_count_") else [0]
        np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), expected)

    child.set_partial_fit_request(sample_weight="batch")
    np.testing.assert_raises(TypeError, model.partial_fit, X, y, sample_weight=weights)
    np.testing.assert_raises(TypeError, model.partial_fit, X, y, batch=weights, unexpected=weights)
    error = 0.0
    for name, metadata in (
        ("alias", {"batch": weights}),
        ("rollback", None),
        ("pair-sized", {"batch": [1.0, 2.0, 4.0, 8.0]}),
        ("empty", {}),
    ):
        assert next(lines).split() == [dtype.__name__, f"incremental-{name}"]
        if metadata is not None:
            model.partial_fit(X, y, **metadata)
        else:
            # sklearn can mutate earlier pairs before rejecting a later update.
            np.testing.assert_raises(
                ValueError, deepcopy(model).partial_fit, X[:5], y[:5], batch=[2.0, 3.0, 4.0],
            )
        error = max(error, check_nb_checkpoint(lines, model, X))
    return error


def check_nb_checkpoint(lines, model, X):
    error = check_checkpoint(lines, model, X)
    counts = np.concatenate([component.class_count_ for component in model.estimators_])
    np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), counts)
    return error


def check_serialized(binary):
    import pandas as pd

    lines = iter(subprocess.check_output([binary, "parity"], text=True).splitlines())
    weights = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    nb_error = 0.0
    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X, y = training_data(dtype)
            table = pd.DataFrame(X, columns=["tokens", "counts", "flags"])
            child = naive_bayes.MultinomialNB(alpha=0.5)
            child.set_fit_request(sample_weight="training")
            child.set_partial_fit_request(sample_weight="batch")
            model = multiclass.OneVsOneClassifier(child).fit(table, y, training=weights)
            assert next(lines).split() == [dtype.__name__, "batch"]
            nb_error = max(nb_error, check_nb_checkpoint(lines, model, table))

            online = multiclass.OneVsOneClassifier(child)
            first = [0, 3]
            online.partial_fit(table.iloc[first], y[first], classes=[7, -3, 2], batch=[3.0, 5.0])
            assert next(lines).split() == [dtype.__name__, "online-first"]
            for component in online.estimators_:
                expected = [0]
                if hasattr(component, "class_count_"):
                    np.testing.assert_array_equal(component.classes_, [0, 1])
                    expected = [1, *component.class_count_]
                np.testing.assert_array_equal(np.fromstring(next(lines), sep=" "), expected)
            online.partial_fit(table, y, batch=weights)
            assert next(lines).split() == [dtype.__name__, "online-resumed"]
            nb_error = max(nb_error, check_nb_checkpoint(lines, online, table))

        X, y = training_data(np.float64)
        kernel = X @ X.T
        child = svm.SVC(kernel="precomputed", C=0.02, tol=1e-9)
        child.set_fit_request(sample_weight=True)
        model = multiclass.OneVsOneClassifier(child)
        model.fit(kernel, y, sample_weight=np.arange(1, 7, dtype=np.float64))
        # Compare fitted children and a rectangular query kernel using SVC solver tolerances.
        svc_error = check_checkpoint(lines, model, kernel[[4, 0, 2]], rtol=3e-5, atol=3e-6)
        np.testing.assert_array_equal(
            np.fromstring(next(lines), sep=" "), np.concatenate(model.pairwise_indices_),
        )
        for component in model.estimators_:
            np.testing.assert_array_equal(component.classes_, [0, 1])
    assert next(lines, None) is None
    print("PASS: 7 restored OvO checkpoints match pinned sklearn.")
    print(f"Max decision errors: MultinomialNB {nb_error:.3g}, SVC {svc_error:.3g}.")


def check_feature_names(binary):
    import pandas as pd

    lines = iter(subprocess.check_output([binary, "feature-names"], text=True).splitlines())
    weights = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
    names = ["tokens", "counts", "flags"]
    swapped = ["counts", "tokens", "flags"]
    error = 0.0
    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X, y = training_data(dtype)
            table = pd.DataFrame(X, columns=names)
            reordered = pd.DataFrame(X, columns=swapped)
            renamed = pd.DataFrame(X, columns=["tokens", "counts", "other"])
            child = naive_bayes.MultinomialNB(alpha=0.5).set_fit_request(sample_weight="training")
            model = multiclass.OneVsOneClassifier(child).fit(table, y, training=weights)
            assert next(lines).split() == [dtype.__name__, "named-weighted"]
            assert next(lines).split() == model.feature_names_in_.tolist() == names
            assert model.n_features_in_ == 3
            for component in model.estimators_:
                np.testing.assert_array_equal(component.classes_, [0, 1])
            error = max(error, check_nb_checkpoint(lines, model, table))
            truth = y.copy()
            truth[0] = y[1]
            np.testing.assert_allclose(
                float(next(lines)), model.score(table, truth, sample_weight=np.arange(1, 7)),
                rtol=1e-15, atol=0,
            )
            np.testing.assert_raises_regex(ValueError, "feature names", model.predict, reordered)
            np.testing.assert_raises_regex(ValueError, "feature names", model.decision_function, renamed)

            model.fit(reordered, y)
            assert next(lines).split() == [dtype.__name__, "named-refit"]
            assert next(lines).split() == model.feature_names_in_.tolist() == swapped
            np.testing.assert_raises_regex(ValueError, "feature names", model.predict, table)
            error = max(error, check_nb_checkpoint(lines, model, reordered))
            model.fit(X, y)
            assert not hasattr(model, "feature_names_in_")

    assert next(lines, None) is None
    print(f"PASS: 4 named OvO/MultinomialNB checkpoints match pinned sklearn. Max decision error {error:.3g}.")


def check_incremental_feature_names(binary):
    import pandas as pd

    lines = iter(subprocess.check_output(
        [binary, "incremental-feature-names"], text=True,
    ).splitlines())
    names = ["tokens", "counts", "flags"]
    error = 0.0
    with config_context(enable_metadata_routing=True):
        for dtype in (np.float32, np.float64):
            X, y = training_data(dtype)
            table = pd.DataFrame(X, columns=names)
            reordered = table[["counts", "tokens", "flags"]]
            child = naive_bayes.MultinomialNB(alpha=0.5)
            child.set_partial_fit_request(sample_weight="batch")
            model = multiclass.OneVsOneClassifier(child)
            model.partial_fit(table, y, classes=[7, -3, 2])
            assert next(lines).split() == [dtype.__name__, "named-incremental-first"]
            assert next(lines).split() == model.feature_names_in_.tolist() == names
            error = max(error, check_nb_checkpoint(lines, model, table))

            weights = [1.0, 2.0, 4.0, 3.0, 5.0, 8.0]
            np.testing.assert_raises_regex(
                ValueError, "feature names", model.partial_fit, reordered, y, batch=weights,
            )
            model.partial_fit(table, y, batch=weights)
            assert next(lines).split() == [dtype.__name__, "named-incremental-weighted"]
            assert next(lines).split() == model.feature_names_in_.tolist() == names
            for component in model.estimators_:
                np.testing.assert_array_equal(component.classes_, [0, 1])
            error = max(error, check_nb_checkpoint(lines, model, table))

    assert next(lines, None) is None
    print(f"PASS: 4 named incremental OvO/MultinomialNB checkpoints match pinned sklearn. "
          f"Max decision error {error:.3g}.")


def check_target_warnings(binary):
    lines = iter(subprocess.check_output([binary], text=True).splitlines())
    rows = np.arange(9)
    X = np.column_stack((rows % 3 * 2 + rows // 3, rows * 5 % 7)).astype(np.float64)
    y = -7 + 5 * (rows % 3)
    batch = multiclass.OneVsOneClassifier(naive_bayes.GaussianNB())
    incremental = multiclass.OneVsOneClassifier(naive_bayes.GaussianNB())
    max_error = 0.0
    for model, method, labels, kwargs in (
        (batch, "fit", y[:, None], {}),
        (batch, "fit", y, {}),
        (incremental, "partial_fit", y[:, None], {"classes": np.unique(y)}),
        (incremental, "partial_fit", y, {}),
    ):
        with catch_warnings(record=True) as recorded:
            simplefilter("always")
            getattr(model, method)(X, labels, **kwargs)
        assert len(recorded) == int(next(lines)) == (labels.ndim == 2)
        for warning in recorded:
            assert warning.category is DataConversionWarning
            assert next(lines) == warning.category.__name__
            assert next(lines) == str(warning.message)
        np.testing.assert_array_equal(literal_eval(next(lines)), model.classes_)
        np.testing.assert_array_equal(literal_eval(next(lines)), model.predict(X))
        native = np.array(literal_eval(next(lines)))
        expected = model.decision_function(X).ravel()
        np.testing.assert_allclose(native, expected, rtol=1e-12, atol=1e-14)
        max_error = max(max_error, np.max(np.abs(native - expected)))
        for component in model.estimators_:
            np.testing.assert_array_equal(literal_eval(next(lines)), component.class_count_)
            np.testing.assert_array_equal(component.classes_, [0, 1])
    assert next(lines, None) is None
    print(f"PASS: 4 OvO/GaussianNB target checkpoints match pinned sklearn. Max decision error {max_error:.3g}.")


if __name__ == "__main__":
    main()
