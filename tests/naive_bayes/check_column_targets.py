"""Compare native single-column Naive Bayes labels against pinned scikit-learn."""

from collections import defaultdict
import inspect
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn import naive_bayes, pipeline, preprocessing
from sklearn.exceptions import DataConversionWarning
from sklearn.utils import multiclass, validation

REFERENCE = Path(__file__).resolve().parents[3] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
ESTIMATORS = ("GaussianNB", "MultinomialNB", "ComplementNB", "BernoulliNB", "CategoricalNB")
PIPELINE_CASES = {("GaussianNB", "bool"), ("MultinomialNB", "string")}


def main(binary):
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True,
    ).strip() == REVISION
    for module, path in (
        (naive_bayes, "sklearn/naive_bayes.py"),
        (pipeline, "sklearn/pipeline.py"),
        (preprocessing.MinMaxScaler, "sklearn/preprocessing/_data.py"),
        (multiclass, "sklearn/utils/multiclass.py"),
        (validation, "sklearn/utils/validation.py"),
    ):
        pinned = subprocess.check_output(["git", "-C", REFERENCE, "show", f"{REVISION}:{path}"])
        assert Path(inspect.getfile(module)).read_bytes() == pinned, path

    classes, rows = {}, defaultdict(list)
    result = subprocess.run([binary], check=True, capture_output=True, text=True, encoding="utf-8")
    assert not result.stderr, result.stderr
    for line in result.stdout.splitlines():
        name, stage, kind, *values = line.split()
        if kind == "classes":
            assert (name, stage) not in classes
            classes[name, stage] = values
        else:
            assert kind == "row"
            rows[name, stage].append(values)

    X = np.array([[0., 3.], [4., 0.], [1., 2.], [3., 1.]])
    weights = np.array([2., 1., 3., 4.])
    for kind, y in (
        ("bool", np.array([True, False, True, False])[:, None]),
        ("string", np.array(["éclair", "apple", "éclair", "apple"])[:, None]),
    ):
        def labels(values):
            assert values.ndim == 1
            assert values.dtype == y.dtype
            if kind == "bool":
                return ["true" if value else "false" for value in values]
            return values.tolist()

        for name in ESTIMATORS:
            estimator = getattr(naive_bayes, name)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", DataConversionWarning)
                fitted = estimator().fit(X, y)
                updated = estimator().partial_fit(X[:2], y[:2], classes=y[:2])
                updated.partial_fit(X[2:], y[2:], classes=y[:2], sample_weight=[1., 2.])
                stages = [("fit", fitted), ("incremental", updated)]
                if (name, kind) in PIPELINE_CASES:
                    scaled = pipeline.make_pipeline(preprocessing.MinMaxScaler(), estimator()).fit(X, y)
                    stages.append(("pipeline", scaled))
            assert sum(w.category == DataConversionWarning for w in caught) == len(stages) + 1

            for stage, expected in stages:
                key = (f"{name}-{kind}", stage)
                *ordered, score = classes.pop(key)
                assert ordered == labels(expected.classes_), key
                label, p0, p1 = zip(*rows.pop(key), strict=True)
                assert list(label) == labels(expected.predict(X)), key
                actual = np.array([p0, p1], dtype=float).T
                np.testing.assert_allclose(actual, expected.predict_proba(X), atol=1e-12, rtol=1e-12, err_msg=str(key))
                np.testing.assert_allclose(float(score), expected.score(X, y, sample_weight=weights), atol=1e-15, rtol=0)
            print(f"PASS {name} {kind} column targets ({', '.join(stage for stage, _ in stages)})")
    assert not classes and not rows


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
