# SPDX-License-Identifier: BSD-3-Clause
"""Compare grouped OutputCode calibration against the pinned sklearn source."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

MULTICLASS = "sklearn/multiclass.py"
CALIBRATION = "sklearn/calibration.py"
SPLIT = "sklearn/model_selection/_split.py"
NB = "sklearn/naive_bayes.py"
PIPELINE = "sklearn/pipeline.py"
SCALER = "sklearn/preprocessing/_data.py"

io.verify_reference([
    MULTICLASS, CALIBRATION, SPLIT, NB, PIPELINE, SCALER,
    "sklearn/utils/_metadata_requests.py",
])

output_code = io.load_pinned(MULTICLASS).OutputCodeClassifier
calibration = io.load_pinned(CALIBRATION).CalibratedClassifierCV
group_kfold = io.load_pinned(SPLIT, register=True).GroupKFold
gaussian_nb = io.load_pinned(NB).GaussianNB
make_pipeline = io.load_pinned(PIPELINE).make_pipeline
standard_scaler = io.load_pinned(SCALER).StandardScaler
for function, path in [
    (output_code.fit, MULTICLASS), (calibration.fit, CALIBRATION),
    (group_kfold._iter_test_indices, SPLIT), (gaussian_nb.fit, NB),
    (make_pipeline, PIPELINE), (standard_scaler.fit, SCALER),
]:
    io.pinned_code(function, path)


def model():
    estimator = gaussian_nb().set_fit_request(sample_weight="training_weight")
    component = calibration(estimator, cv=group_kfold(3))
    component.set_fit_request(sample_weight="calibration_weight")
    return output_code(component, random_state=17, code_size=2)


def main(binary):
    rows = np.arange(36)
    label = rows % 3
    X = np.column_stack((
        ((rows * 17) % 29 + 11 * label) / 8,
        ((rows * 11) % 19 + 9 * ((label + 1) % 3)) / 8,
    ))
    y = 7 * label - 4
    groups = rows // 6
    weights = {"training_weight": 1.0 + rows % 7, "calibration_weight": 1.0 + rows % 5}

    records = {}
    for line in subprocess.check_output([binary], text=True).splitlines():
        case, key, *values = line.split()
        records.setdefault((case, key), []).append(values)

    def compare(name, estimator, X_component):
        np.testing.assert_array_equal(
            np.asarray(records[name, "class"], dtype=int).ravel(), estimator.classes_
        )
        np.testing.assert_array_equal(
            np.asarray(records[name, "predict"], dtype=int).ravel(),
            estimator.predict(X_component),
        )
        book = np.asarray(records[name, "book"], dtype=float)
        assert book.shape == (estimator.code_book_.size, 3)
        class_count, column_count = estimator.code_book_.shape
        np.testing.assert_array_equal(book[:, 0], np.repeat(np.arange(column_count), class_count))
        np.testing.assert_array_equal(book[:, 1], np.tile(np.arange(class_count), column_count))
        np.testing.assert_array_equal(book[:, 2], estimator.code_book_.ravel(order="F"))
        expected = []
        for column, child in enumerate(estimator.estimators_):
            if isinstance(child, calibration):
                positive = child.predict_proba(X_component)[:, 1]
                expected.extend((column, row, value) for row, value in enumerate(positive))
        assert 0 < len(expected) < len(rows) * len(estimator.estimators_)
        actual = np.asarray(records[name, "proba"], dtype=float)
        expected = np.asarray(expected)
        np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
        # Native and sklearn sigmoid calibration can finish at slightly different parameters.
        np.testing.assert_allclose(actual[:, 2], expected[:, 2], atol=1e-7, rtol=0)
        error = np.max(np.abs(actual[:, 2] - expected[:, 2]))
        print(f"PASS {name}: exact classes, codebook and predictions, "
              f"{len(actual)} probabilities (max error {error:.3g})")

    with config_context(enable_metadata_routing=True):
        compare("groups", model().fit(X, y, groups=groups), X)
        compare("joint", model().fit(X, y, groups=groups, **weights), X)
        pipe = make_pipeline(standard_scaler().set_fit_request(sample_weight="scaler_weight"), model())
        pipe.fit(X, y, groups=groups, scaler_weight=weights["training_weight"], **weights)
        compare("pipeline", pipe[-1], pipe[0].transform(X))


if __name__ == "__main__":
    main(sys.argv[1])
