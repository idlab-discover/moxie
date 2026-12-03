"""Compare SVM input widths and FrozenEstimator forwarding with the scikit-learn 1.9.1 wheel."""

from pathlib import Path
import subprocess

import numpy as np
from sklearn.base import clone
from sklearn.frozen import FrozenEstimator
from sklearn.svm import LinearSVR, NuSVR, OneClassSVM, SVR

ROOT = Path(__file__).resolve().parent


def main():
    X = (np.arange(6) - 2.5).reshape(-1, 1)
    wider = np.column_stack((X, np.arange(6) % 2))
    y = 2 * X[:, 0]
    cases = [
        ("SVR", SVR(kernel="linear"), wider, y),
        ("NuSVR", NuSVR(kernel="linear"), wider, y),
        ("LinearSVR", LinearSVR(random_state=0), wider, y),
        ("OneClassSVM", OneClassSVM(), wider, None),
        ("precomputed-SVR", SVR(kernel="precomputed"), X @ X.T, y),
    ]
    output = subprocess.check_output(
        [ROOT / "builds/test_fitted_feature_count"], text=True
    )
    actual = {}
    for line in output.splitlines():
        name, direct, frozen = line.split()
        actual[name] = (int(direct), int(frozen))

    expected = {}
    for name, model, features, target in cases:
        assert not hasattr(model, "n_features_in_"), name
        if name != "precomputed-SVR":
            assert model.fit(X, target).n_features_in_ == 1, name
        model.fit(features, target)
        assert not hasattr(clone(model), "n_features_in_"), name
        frozen = FrozenEstimator(model)
        assert clone(frozen).n_features_in_ == model.n_features_in_, name
        expected[name] = (model.n_features_in_, frozen.n_features_in_)

    python_callable = SVR(kernel=lambda X, training: X @ training.T).fit(wider, y)
    assert not hasattr(python_callable, "n_features_in_")
    assert not hasattr(FrozenEstimator(python_callable), "n_features_in_")
    native_width = wider.shape[1]
    expected["callable-SVR"] = (native_width, native_width)
    assert actual == expected, (actual, expected)
    print("PASS sklearn 1.9.1 SVM and FrozenEstimator fitted input widths")


if __name__ == "__main__":
    main()
