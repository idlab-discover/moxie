"""Compare native integer Naive Bayes labels with pinned scikit-learn."""

from collections import defaultdict
import inspect
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from sklearn import naive_bayes, pipeline, preprocessing
from sklearn.exceptions import DataConversionWarning
from sklearn.utils import multiclass

REFERENCE = Path(__file__).resolve().parents[3] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"
DTYPES = ("int8", "int16", "int32", "uint8", "uint16", "uint32", "uint64")
ESTIMATORS = ("GaussianNB", "MultinomialNB", "ComplementNB", "BernoulliNB", "CategoricalNB")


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
    scores = {}
    for line in subprocess.check_output([binary], text=True).splitlines():
        name, dtype, stage, *values = line.split()
        if stage == "score":
            scores[name, dtype] = float(values[0])
        else:
            label, p0, p1 = values
            records[name, dtype, stage].append((int(label), (float(p0), float(p1))))

    X = np.array([[0., 3.], [4., 0.], [1., 2.], [3., 1.]])
    for dtype in DTYPES:
        info = np.iinfo(dtype)
        low = info.max - 1 if dtype == "uint64" else info.min
        y = np.array([info.max, low] * 2, dtype=dtype)
        for name in ESTIMATORS if dtype == "uint64" else ("GaussianNB",):
            estimator = getattr(naive_bayes, name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DataConversionWarning)
                fitted = estimator().fit(X, y[:, None])
                updated = estimator().partial_fit(X[:2], y[:2, None], classes=y[:2])
                updated.partial_fit(X[2:], y[2:, None], sample_weight=[1., 2.])
            stages = {"fit": fitted, "archive": fitted, "incremental": updated}
            if dtype == "uint64" and name == "MultinomialNB":
                stages["pipeline"] = pipeline.make_pipeline(
                    preprocessing.MinMaxScaler(), estimator(),
                ).fit(X, y)
            for stage, expected in stages.items():
                assert expected.classes_.dtype == y.dtype
                np.testing.assert_array_equal(expected.classes_, np.array([low, info.max], dtype=dtype))
                labels, probabilities = zip(*records.pop((name, dtype, stage)), strict=True)
                prediction = expected.predict(X)
                assert prediction.dtype == y.dtype
                np.testing.assert_array_equal(np.array(labels, dtype=dtype), prediction)
                np.testing.assert_allclose(
                    probabilities, expected.predict_proba(X), rtol=1e-12, atol=1e-12,
                    err_msg=f"{name} {dtype} {stage}",
                )
            np.testing.assert_allclose(
                scores.pop((name, dtype)), updated.score(X, y, sample_weight=[1., 2., 3., 4.]),
                rtol=0, atol=1e-15,
            )
            print(f"PASS {name} {dtype}: fit, archive, incremental update, weighted score"
                  + (", Pipeline" if "pipeline" in stages else ""))
    assert not records and not scores, (records.keys(), scores.keys())


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
