"""Compare nested GaussianProcessClassifier pipelines with pinned scikit-learn."""

from inspect import getfile
from pathlib import Path
import sys

import numpy as np
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io


def main():
    sources = {
        GaussianProcessClassifier: "sklearn/gaussian_process/_gpc.py",
        Pipeline: "sklearn/pipeline.py",
        StandardScaler: "sklearn/preprocessing/_data.py",
    }
    io.verify_reference(list(sources.values()))
    for estimator, relative in sources.items():
        assert Path(getfile(estimator)).read_bytes() == (io.REFERENCE / relative).read_bytes(), (
            f"Install scikit-learn built from {io.REVISION} to compare {relative}"
        )

    X = np.arange(-4, 5, dtype=np.float64).reshape(-1, 1)
    y = np.repeat([9, -7, 2], 3)
    replacement = np.repeat([4, -2], [4, 5])
    pipe = make_pipeline(
        StandardScaler(),
        make_pipeline(StandardScaler(), GaussianProcessClassifier(optimizer=None)),
    ).fit(X, y)
    output = io.run(ROOT, ROOT / "builds/tests/pipeline/test_gaussian_process_classes", capture=True)
    actual = io.parse_results(output.stdout)["gpc"]
    error = io.close(actual.pop("probabilities"), pipe.predict_proba(X), 0, 1e-10, "GPC probability columns")
    expected = {
        "estimator_classes": pipe[-1][-1].classes_,
        "inner_classes": pipe[-1].classes_,
        "classes": pipe.classes_,
        "predictions": pipe.predict(X),
        "clone_classes": clone(pipe).fit(X, replacement).classes_,
        "original_classes": pipe.classes_,
        "refit_classes": pipe.fit(X, replacement).classes_,
    }
    assert actual.keys() == expected.keys()
    for stage, classes in expected.items():
        np.testing.assert_array_equal(actual[stage], classes, err_msg=stage)
    print(f"PASS: GPC classes and predictions match exactly. Maximum probability error {error:.3g}.")


if __name__ == "__main__":
    main()
