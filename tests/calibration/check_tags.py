# SPDX-License-Identifier: BSD-3-Clause
"""Compare the shared tag fields to pinned scikit-learn calibration."""

from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
tag_path = "sklearn/utils/_tags.py"
nb_path = "sklearn/naive_bayes.py"
io.verify_reference([calibration_path, tag_path, nb_path])
calibrated = io.load_pinned(calibration_path).CalibratedClassifierCV
get_tags = io.load_pinned(tag_path).get_tags
gaussian_nb = io.load_pinned(nb_path).GaussianNB
io.pinned_code(calibrated.__sklearn_tags__, calibration_path)

rows = np.arange(12)
y = rows % 2
X = (2 * y + rows / 10).reshape(-1, 1)
expected = []
for name, model, labels in (
    ("default", calibrated(cv=2), y),
    ("numeric", calibrated(gaussian_nb(), cv=2, method="isotonic"), y),
    ("string", calibrated(gaussian_nb(), cv=2, method="temperature"), np.where(y, "zèbre", "ant")),
):
    for fitted in (False, True):
        if fitted:
            model.fit(X, labels)
        tags = get_tags(model)
        fields = (fitted, tags.input_tags.one_d_array, tags.input_tags.two_d_array, tags._skip_test)
        expected.append(" ".join([name, *(str(int(field)) for field in fields)]))

native = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert native == expected, (native, expected)
print(f"PASS: {len(expected)} calibration tag comparisons")
