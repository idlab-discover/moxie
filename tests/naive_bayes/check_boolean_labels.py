"""Compare Boolean targets for five native Naive Bayes classifiers with pinned sklearn."""

from collections import defaultdict
import inspect
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import naive_bayes, pipeline, preprocessing
from sklearn.utils import multiclass

REFERENCE = Path(__file__).resolve().parents[3] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main(binary):
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True,
    ).strip() == REVISION
    for module, path in (
        (naive_bayes, "sklearn/naive_bayes.py"),
        (pipeline, "sklearn/pipeline.py"),
        (preprocessing.MinMaxScaler, "sklearn/preprocessing/_data.py"),
        (multiclass, "sklearn/utils/multiclass.py"),
    ):
        pinned = subprocess.check_output(["git", "-C", REFERENCE, "show", f"{REVISION}:{path}"])
        assert Path(inspect.getfile(module)).read_bytes() == pinned, path

    records = defaultdict(list)
    for line in subprocess.check_output([binary], text=True).splitlines():
        name, stage, label, p0, p1 = line.split()
        assert label in ("0", "1")
        records[name, stage].append((label == "1", float(p0), float(p1)))

    X = np.array([[0., 3.], [4., 0.], [1., 2.], [3., 1.]])
    y = np.array([False, True, False, True])[::-1]
    for name in ("GaussianNB", "MultinomialNB", "ComplementNB", "BernoulliNB", "CategoricalNB"):
        estimator = getattr(naive_bayes, name)
        fitted = estimator().fit(X, y)
        updated = estimator().partial_fit(X[:2], y[:2], classes=[True, False])
        updated.partial_fit(X[2:], y[2:], sample_weight=[1., 2.])
        scaled = pipeline.make_pipeline(preprocessing.MinMaxScaler(), estimator()).fit(X, y)
        for stage, expected in (
            ("fit", fitted), ("archive", fitted), ("incremental", updated), ("pipeline", scaled),
        ):
            assert expected.classes_.dtype == np.dtype(bool)
            np.testing.assert_array_equal(expected.classes_, [False, True])
            labels, probabilities = np.split(np.asarray(records.pop((name, stage))), [1], axis=1)
            predictions = expected.predict(X)
            assert predictions.dtype == np.dtype(bool)
            np.testing.assert_array_equal(labels[:, 0].astype(bool), predictions)
            np.testing.assert_allclose(
                probabilities, expected.predict_proba(X), rtol=1e-12, atol=1e-12,
                err_msg=f"{name} {stage}",
            )
        print(f"PASS {name} Boolean labels in fit, archive, incremental updates, and Pipeline")
    assert not records, records.keys()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
