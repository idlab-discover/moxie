# SPDX-License-Identifier: BSD-3-Clause
"""Compare the native grouped calibration paths with pinned scikit-learn."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn import config_context


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compose_parity_io as io

calibration_path = "sklearn/calibration.py"
split_path = "sklearn/model_selection/_split.py"
validation_path = "sklearn/model_selection/_validation.py"
nb_path = "sklearn/naive_bayes.py"
pipeline_path = "sklearn/pipeline.py"
scalers_path = "sklearn/preprocessing/_data.py"
encoder_path = "sklearn/preprocessing/_target_encoder.py"
base_encoders_path = "sklearn/preprocessing/_encoders.py"
pls_path = "sklearn/cross_decomposition/_pls.py"
io.verify_reference([
    calibration_path, split_path, validation_path, nb_path, pipeline_path, scalers_path,
    encoder_path, base_encoders_path, "sklearn/preprocessing/_target_encoder_fast.pyx",
    "sklearn/utils/_typedefs.pxd", pls_path,
])
make_pipeline = io.load_pinned(pipeline_path).make_pipeline
StandardScaler = io.load_pinned(scalers_path).StandardScaler
io.pinned_code(StandardScaler.fit, scalers_path)
split = io.load_pinned(split_path)
calibration = io.load_pinned(calibration_path)
calibration.check_cv = split.check_cv
calibration.cross_val_predict = io.load_pinned(validation_path).cross_val_predict
CalibratedClassifierCV = calibration.CalibratedClassifierCV
GaussianNB = io.load_pinned(nb_path).GaussianNB
io.pinned_code(CalibratedClassifierCV.fit, calibration_path)
io.pinned_code(GaussianNB.fit, nb_path)
io.pinned_code(split.GroupKFold._iter_test_indices, split_path)
io.pinned_code(split.StratifiedGroupKFold._iter_test_indices, split_path)


def grouped_weighted_prefix(row, label, groups, weight, training_weight):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "discriminant_analysis"))
    from oracle import load_target_encoder

    # The pinned extension expects a column-major ordinal encoding.
    io.load_pinned(base_encoders_path, register=True)
    TargetEncoder = load_target_encoder()
    io.pinned_code(TargetEncoder.fit_transform, encoder_path)
    io.pinned_code(TargetEncoder._transform, base_encoders_path)
    PLSRegression = io.load_pinned(pls_path).PLSRegression
    io.pinned_code(PLSRegression.fit_transform, pls_path)

    class XScoresPLS(PLSRegression):
        def fit_transform(self, X, y=None):
            # Mojo's FitTransformer returns only the feature projection.
            return super().fit_transform(X, y)[0]

    X = np.column_stack(((row + row // 5) % 3, (row * row + row // 4) % 5)).astype(str)
    with config_context(enable_metadata_routing=True):
        encoder = TargetEncoder(
            cv=split.GroupKFold(3).set_split_request(groups=True), smooth=1.0,
        )
        scaler = StandardScaler().set_fit_request(sample_weight="scaler_weight")
        calibrator = CalibratedClassifierCV(
            GaussianNB().set_fit_request(sample_weight="training_weight"),
            cv=split.GroupKFold(3, shuffle=True, random_state=17),
        ).set_fit_request(sample_weight="calibration_weight")
        prefix = make_pipeline(
            encoder, make_pipeline(scaler, XScoresPLS(n_components=1, scale=False)),
        )
        pipe = make_pipeline(make_pipeline("passthrough", prefix), calibrator)
        pipe.fit(
            X, label, groups=groups, scaler_weight=weight,
            calibration_weight=weight, training_weight=training_weight,
        )
        return pipe.predict_proba(X)


def main(binary):
    models = (
        "float", "numeric", "string", "nested_float", "pipeline_numeric", "pipeline_string",
        "weighted_nested_float", "weighted_pipeline_numeric", "weighted_pipeline_string",
        "grouped_weighted_prefix",
    )
    actual = {name: [] for name in models}
    for line in subprocess.check_output([binary], text=True).splitlines():
        name, p0, p1 = line.split()
        actual[name].append((float(p0), float(p1)))

    row = np.arange(24)
    label = row % 2
    X = np.column_stack(
        (((row * 17) % 29 + 5 * label) / 8, ((row * 11) % 19 + 3 * label) / 4)
    )
    groups = 2**53 + row // 4
    weight = 1 + row % 5
    training_weight = 1 + row % 7
    with config_context(enable_metadata_routing=True):
        base = GaussianNB().set_fit_request(sample_weight="training_weight")
        model = CalibratedClassifierCV(
            base, cv=split.GroupKFold(3, shuffle=True, random_state=17)
        )
        model.fit(X, label, groups=groups, sample_weight=weight, training_weight=training_weight)
        expected_float = model.predict_proba(X)

        string_labels = np.where(label == 0, "ant", "zebra")
        model = CalibratedClassifierCV(
            GaussianNB().set_fit_request(sample_weight=True), cv=split.GroupKFold(3),
            method="temperature",
        )
        model.fit(X, string_labels, groups=(row // 4).astype(str), sample_weight=weight)
        expected_string = model.predict_proba(X)

        nested = make_pipeline(
            StandardScaler(with_mean=False, with_std=False),
            make_pipeline(
                StandardScaler(),
                CalibratedClassifierCV(
                    GaussianNB(), cv=split.GroupKFold(3, shuffle=True, random_state=17),
                ),
            ),
        )
        io.pinned_code(type(nested).fit, pipeline_path)
        nested.fit(X, label, groups=groups)
        expected_nested = nested.predict_proba(X)

        weighted_nested = make_pipeline(
            StandardScaler(with_mean=False, with_std=False).set_fit_request(sample_weight=False),
            make_pipeline(
                StandardScaler().set_fit_request(sample_weight="scaler_weight"),
                CalibratedClassifierCV(
                    GaussianNB().set_fit_request(sample_weight="training_weight"),
                    cv=split.GroupKFold(3, shuffle=True, random_state=17),
                ).set_fit_request(sample_weight="calibration_weight"),
            ),
        )
        weighted_nested.fit(
            X, label, groups=groups, scaler_weight=weight,
            calibration_weight=weight, training_weight=training_weight,
        )
        expected_weighted_nested = weighted_nested.predict_proba(X)

        string_pipeline = make_pipeline(
            StandardScaler(), CalibratedClassifierCV(
                GaussianNB(), cv=split.GroupKFold(3), method="temperature",
            ),
        )
        string_pipeline.fit(X, string_labels, groups=(row // 4).astype(str))
        expected_string_pipeline = string_pipeline.predict_proba(X)

        weighted_string_pipeline = make_pipeline(
            StandardScaler().set_fit_request(sample_weight=False),
            CalibratedClassifierCV(
                GaussianNB().set_fit_request(sample_weight=True),
                cv=split.GroupKFold(3), method="temperature",
            ).set_fit_request(sample_weight=True),
        )
        weighted_string_pipeline.fit(
            X, string_labels, groups=(row // 4).astype(str), sample_weight=weight,
        )
        expected_weighted_string_pipeline = weighted_string_pipeline.predict_proba(X)

    # The pinned pooled path passes only estimator metadata to cross_val_predict.
    numeric = 2**53 + label
    folds = list(split.StratifiedGroupKFold(3).split(X, numeric, groups))
    model = CalibratedClassifierCV(GaussianNB(), cv=folds, method="isotonic", ensemble=False)
    model.fit(X, numeric, sample_weight=weight)
    expected_numeric = model.predict_proba(X)
    numeric_pipeline = make_pipeline(
        StandardScaler(), CalibratedClassifierCV(
            GaussianNB(), cv=folds, method="isotonic", ensemble=False,
        ),
    )
    numeric_pipeline.fit(X, numeric)
    expected_numeric_pipeline = numeric_pipeline.predict_proba(X)
    with config_context(enable_metadata_routing=True):
        weighted_numeric_pipeline = make_pipeline(
            StandardScaler().set_fit_request(sample_weight=False),
            CalibratedClassifierCV(
                GaussianNB().set_fit_request(sample_weight=False),
                cv=folds, method="isotonic", ensemble=False,
            ).set_fit_request(sample_weight=True),
        )
        weighted_numeric_pipeline.fit(X, numeric, sample_weight=weight)
        expected_weighted_numeric_pipeline = weighted_numeric_pipeline.predict_proba(X)
    expected_combined_prefix = grouped_weighted_prefix(row, label, groups, weight, training_weight)
    for name, expected, tolerance in (
        ("float", expected_float, 1e-7),
        ("numeric", expected_numeric, 2e-12),
        ("string", expected_string, 2e-7),
        ("nested_float", expected_nested, 1e-7),
        ("pipeline_numeric", expected_numeric_pipeline, 2e-12),
        ("pipeline_string", expected_string_pipeline, 2e-7),
        ("weighted_nested_float", expected_weighted_nested, 1e-7),
        ("weighted_pipeline_numeric", expected_weighted_numeric_pipeline, 2e-12),
        ("weighted_pipeline_string", expected_weighted_string_pipeline, 2e-7),
        ("grouped_weighted_prefix", expected_combined_prefix, 1e-7),
    ):
        np.testing.assert_allclose(actual[name], expected, rtol=0, atol=tolerance)
        print(f"{name}: {expected.size} probabilities, max absolute error "
              f"{np.max(np.abs(np.asarray(actual[name]) - expected)):.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
