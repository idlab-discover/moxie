# SPDX-License-Identifier: BSD-3-Clause
"""Compare fold-local preprocessing and Naive Bayes calibration with sklearn."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context
from sklearn.utils import _metadata_requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import compose_parity_io as io

sources = {
    "calibration": "sklearn/calibration.py",
    "naive_bayes": "sklearn/naive_bayes.py",
    "pipeline": "sklearn/pipeline.py",
    "scalers": "sklearn/preprocessing/_data.py",
}
routing = "sklearn/utils/_metadata_requests.py"
frozen_source = "sklearn/frozen/_frozen.py"
io.verify_reference([*sources.values(), routing, frozen_source])
assert Path(_metadata_requests.__file__).read_bytes() == (io.REFERENCE / routing).read_bytes()
calibration, nb, pipeline, scalers = map(io.load_pinned, sources.values())
FrozenEstimator = io.load_pinned(frozen_source).FrozenEstimator
calibration.FrozenEstimator = FrozenEstimator
io.pinned_code(FrozenEstimator.fit, frozen_source)
io.pinned_code(calibration.CalibratedClassifierCV.fit, sources["calibration"])
io.pinned_code(nb.GaussianNB.fit, sources["naive_bayes"])
io.pinned_code(nb.MultinomialNB.fit, sources["naive_bayes"])
io.pinned_code(pipeline.Pipeline.fit, sources["pipeline"])
io.pinned_code(scalers.StandardScaler.fit, sources["scalers"])
io.pinned_code(scalers.MinMaxScaler.fit, sources["scalers"])

i = np.arange(36)
label = i % 2
X = np.column_stack((1.5 * label + (7 * i) % 11 / 4, (5 * i) % 13 / 2 - label))
y = np.where(label == 0, 9, -3).astype(np.int64)
weights = 1.0 + i % 5
q = np.arange(5)
query = np.column_stack((q / 2, (7 * q) % 9 / 2))
native = io.parse_results(subprocess.check_output([sys.argv[1]], text=True))
assert set(native) == {
    "gaussian", "gaussian_scaler", "multinomial", "list_weights",
    "aliased_ensemble", "shared_pooled", "frozen_list", "frozen_array",
    "native_numeric",
}

with config_context(enable_metadata_routing=True):
    gaussian = calibration.CalibratedClassifierCV(
        pipeline.make_pipeline(
            scalers.StandardScaler().set_fit_request(sample_weight=False),
            nb.GaussianNB().set_fit_request(sample_weight=True),
        ),
        cv=3,
    ).fit(X, y, sample_weight=weights)
    aliased = calibration.CalibratedClassifierCV(
        pipeline.make_pipeline(
            scalers.StandardScaler().set_fit_request(sample_weight="scaling"),
            nb.GaussianNB().set_fit_request(sample_weight="training"),
        ),
        cv=3,
    ).fit(X, y, sample_weight=weights, scaling=1.0 + i % 3, training=(2.0 + i % 7) / 2)
    pooled = calibration.CalibratedClassifierCV(
        pipeline.make_pipeline(
            scalers.StandardScaler().set_fit_request(sample_weight=True),
            nb.GaussianNB().set_fit_request(sample_weight=True),
        ),
        cv=3, ensemble=False,
    ).fit(X.astype(np.float32), y, sample_weight=weights)
    list_weights = calibration.CalibratedClassifierCV(
        pipeline.make_pipeline(
            scalers.MinMaxScaler(clip=True),
            nb.MultinomialNB().set_fit_request(sample_weight="training"),
        ),
        cv=3,
    ).fit(X, y, training=weights)
    native_numeric = calibration.CalibratedClassifierCV(
        pipeline.make_pipeline(
            scalers.MinMaxScaler(clip=True),
            nb.MultinomialNB().set_fit_request(sample_weight="training"),
        ),
        cv=3,
    ).fit(
        X.astype(np.float32), y.astype(np.float32),
        training=weights, sample_weight=weights + 1.0,
    )
    assert native_numeric.classes_.dtype == np.float32
multinomial = calibration.CalibratedClassifierCV(
    pipeline.make_pipeline(scalers.MinMaxScaler(clip=True), nb.MultinomialNB()),
    method="isotonic",
    cv=3,
    ensemble=False,
).fit(X.astype(np.float32), y)

frozen_list = calibration.CalibratedClassifierCV(FrozenEstimator(
    pipeline.make_pipeline(scalers.StandardScaler(), nb.GaussianNB()).fit(X, y)
)).fit(X + 0.375, y, sample_weight=weights)
frozen_array = calibration.CalibratedClassifierCV(FrozenEstimator(
    pipeline.make_pipeline(scalers.MinMaxScaler(clip=True), nb.MultinomialNB())
    .fit(X.astype(np.float32), y.astype(np.float32))
)).fit((X + 0.375).astype(np.float32), y, sample_weight=weights)

means = [pair.estimator.named_steps.standardscaler.mean_
         for pair in gaussian.calibrated_classifiers_]
io.close(native["gaussian_scaler"]["means"], means, 0, 1e-14, "fold-local scaler means")
for name, model, features, atol in (
    ("gaussian", gaussian, query, 1e-7),
    ("multinomial", multinomial, query.astype(np.float32), 2e-6),
    ("list_weights", list_weights, query, 1e-7),
    ("aliased_ensemble", aliased, query, 1e-7),
    ("shared_pooled", pooled, query.astype(np.float32), 2e-6),
    ("frozen_list", frozen_list, query, 1e-7),
    ("frozen_array", frozen_array, query.astype(np.float32), 2e-6),
    ("native_numeric", native_numeric, query.astype(np.float32), 2e-6),
):
    actual = native[name]
    io.close(actual["classes"].ravel(), model.classes_, 0, 0, f"{name} classes")
    io.close(actual["predictions"].ravel(), model.predict(features), 0, 0,
             f"{name} predictions")
    error = io.close(actual["probabilities"], model.predict_proba(features), 0, atol,
                     f"{name} probabilities")
    if "means" in actual:
        fitted = [pair.estimator.named_steps for pair in model.calibrated_classifiers_]
        io.close(actual["means"], [steps.standardscaler.mean_ for steps in fitted],
                 0, 1e-14, f"{name} scaler means")
        io.close(actual["counts"], [steps.gaussiannb.class_count_ for steps in fitted],
                 0, 0, f"{name} weighted class counts")
    print(f"PASS {name}, exact classes and predictions, max probability error {error:.3g}")
