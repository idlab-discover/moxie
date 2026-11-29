# SPDX-License-Identifier: BSD-3-Clause
"""Compare routed calibration permutation scores with pinned scikit-learn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.metrics import accuracy_score, make_scorer
from sklearn.utils import _metadata_requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
bayes_path = "sklearn/naive_bayes.py"
split_path = "sklearn/model_selection/_split.py"
selection_path = "sklearn/model_selection/_validation.py"
validation_path = "sklearn/utils/validation.py"
routing_path = "sklearn/utils/_metadata_requests.py"
io.verify_reference([
    calibration_path, bayes_path, split_path, selection_path, validation_path, routing_path,
])
assert Path(_metadata_requests.__file__).read_bytes() == (io.REFERENCE / routing_path).read_bytes()

split = io.load_pinned(split_path, register=True)
selection = io.load_pinned(selection_path, register=True)
calibration = io.load_pinned(calibration_path)
validation = io.load_pinned(validation_path)
selection._check_method_params = validation._check_method_params
calibration._check_method_params = validation._check_method_params
gaussian_nb = io.load_pinned(bayes_path).GaussianNB
io.pinned_code(selection.permutation_test_score, selection_path)
io.pinned_code(selection._permutation_test_score, selection_path)
io.pinned_code(calibration.CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(gaussian_nb.fit, bayes_path)
assert selection.check_cv is split.check_cv

rows = np.arange(60)
labels = rows % 3
X = np.column_stack((2 * labels + rows % 7, rows % 5 - labels)).astype(np.float64)
y = (5 * labels - 7).astype(np.float64)
string_y = np.array(["éland", "ant", "yak"])[labels]
numeric_y = (1 << 54) + labels.astype(np.int64)
params = {
    "sample_weight": 1.0 + (rows * 5) % 11,
    "training_weight": 1.0 + (rows * 2) % 7,
    "scoring_weight": 1.0 + (rows * 7) % 13,
}
observed = np.array(subprocess.check_output([sys.argv[1]], text=True).splitlines(), dtype=float)
observed = observed.reshape(3, 9)


with config_context(enable_metadata_routing=True):
    base = gaussian_nb().set_fit_request(sample_weight="training_weight")
    model = calibration.CalibratedClassifierCV(base, cv=2)
    model.set_fit_request(sample_weight=True).set_score_request(sample_weight="scoring_weight")
    scorer = make_scorer(accuracy_score).set_score_request(sample_weight="scoring_weight")
    cases = (
        ("Float64, default folds", X, y, {}),
        ("strings with Float32 features, fixed folds and explicit scorer",
         X.astype(np.float32), string_y,
         {"cv": list(split.StratifiedKFold().split(X, string_y)), "scoring": scorer}),
        ("Int64, shuffled stratified splitter", X, numeric_y,
         {"cv": split.StratifiedKFold(3, shuffle=True, random_state=17)}),
    )
    for actual, (name, features, target, options) in zip(observed, cases, strict=True):
        score, scores, pvalue = selection.permutation_test_score(
            model, features, target, params=params, n_permutations=7, random_state=42, **options,
        )
        expected = np.r_[score, scores]
        # Fold means may sum in a different order. The p-value is an exact count.
        np.testing.assert_allclose(actual[:-1], expected, atol=2e-15, rtol=0)
        np.testing.assert_equal(actual[-1], pvalue)
        print(f"PASS routed permutations ({name}): max score difference "
              f"{np.max(np.abs(actual[:-1] - expected)):.3g}, exact p-value")

    with np.testing.assert_raises_regex(TypeError, "unknown_weight"):
        selection.permutation_test_score(model, X, y, params={**params, "unknown_weight": rows})
    model.set_fit_request(sample_weight=None)
    with np.testing.assert_raises_regex(UnsetMetadataPassedError, "sample_weight"):
        selection.permutation_test_score(model, X, y, params=params)
    print("PASS pinned permutation routing rejects unknown keys and unset requests")
