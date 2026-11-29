"""Compare weighted OneClassSVM pipelines against pinned scikit-learn."""

from importlib import import_module
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from compose_parity_io import verify_reference


def main():
    sources = {
        "sklearn/base.py",
        "sklearn/pipeline.py",
        "sklearn/preprocessing/_data.py",
        "sklearn/svm/_base.py",
        "sklearn/svm/_classes.py",
        "sklearn/utils/_metadata_requests.py",
    }
    verify_reference(sources)
    for relative in sources:
        module = import_module(relative.removesuffix(".py").replace("/", "."))
        assert Path(module.__file__).read_bytes() == (
            ROOT.parent / "scikit-learn" / relative
        ).read_bytes()

    X = np.array(
        [[-6, -3], [-5, -2], [-4, -3], [-3, -2], [3, 3], [4, 2], [5, 3], [6, 2], [0, 9]],
        dtype=np.float64,
    )
    metadata = {
        "scale_weight": np.arange(1.0, 10.0),
        "svm_weight": np.array([1, 2, 3, 4, 5, 6, 7, 8, 0], dtype=np.float64),
    }
    with config_context(enable_metadata_routing=True):
        pipe = make_pipeline(
            StandardScaler().set_fit_request(sample_weight="scale_weight"),
            OneClassSVM(nu=0.6).set_fit_request(sample_weight="svm_weight"),
        )
        predicted = pipe.fit(X, **metadata).predict(X)
        fitted_and_predicted = pipe.fit_predict(X, **metadata)

    output = subprocess.check_output(
        [ROOT / "families/svm/builds/test_one_class_weight_routing"], text=True
    )
    rows = [line.split() for line in output.splitlines()]
    labels = np.array([row[1:] for row in rows if row[0] == "label"], dtype=np.int64)
    support = [int(row[1]) for row in rows if row[0] == "support"]
    offset = [float(row[1]) for row in rows if row[0] == "offset"]
    np.testing.assert_array_equal(labels, np.column_stack((predicted, fitted_and_predicted)))
    np.testing.assert_array_equal(support, pipe[-1].support_)
    np.testing.assert_allclose(offset, pipe[-1].offset_, rtol=2e-7, atol=2e-8)
    print("PASS pinned sklearn OneClassSVM Pipeline fit and fit_predict weight routing")


if __name__ == "__main__":
    main()
