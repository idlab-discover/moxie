"""Check exact typed SVM array labels against the pinned scikit-learn build."""

from pathlib import Path
import subprocess

import numpy as np
from pandas import DataFrame
from sklearn.svm import LinearSVC, NuSVC, SVC, _base, _classes

from classifier_array_targets_parity import REFERENCE, REVISION, ROOT


def linear_kernel(X, Y):
    return X.astype(np.float64) @ Y.astype(np.float64).T


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (_base, _classes):
        path = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(
            ["git", "-C", REFERENCE, "show", f"{REVISION}:{path}"]
        )
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    X = np.column_stack((np.arange(8) - 3.5, np.arange(8) % 2)).astype(np.float32)
    X64 = X.astype(np.float64)
    frame = DataFrame(X, columns=["position", "group"])
    first = 2**53
    second = first + 1
    backing = np.full(16, -99, dtype=np.int64)
    y = backing[1::2]
    y[:] = [second] * 4 + [first] * 4
    truth = backing.copy()[1::2]
    truth[1] = first
    truth[6] = second
    weights = np.arange(1.0, 9.0)

    native = subprocess.check_output([ROOT / "builds/test_typed_array_targets"], text=True)
    output = iter(native.splitlines())
    cases = (
        ("svc", SVC(kernel="linear", tol=1e-9), X64),
        ("nu-svc", NuSVC(kernel="linear", nu=0.25, tol=1e-9), frame),
        ("linear-svc", LinearSVC(dual=False, random_state=0, tol=1e-9), frame),
        ("svc-callable", SVC(kernel=linear_kernel, tol=1e-9), X),
        ("nu-svc-callable", NuSVC(kernel=linear_kernel, nu=0.25, tol=1e-9), X64),
    )
    for name, model, features in cases:
        model.fit(features, y, sample_weight=weights)
        actual_name, low, high, score = next(output).split()
        assert actual_name == name
        assert model.classes_.dtype == np.int64
        np.testing.assert_array_equal([int(low), int(high)], model.classes_)
        prediction = model.predict(features)
        assert prediction.dtype == np.int64
        np.testing.assert_array_equal(
            [int(next(output)) for _ in y], prediction
        )
        # Only Float64 division of integer weight sums can round.
        np.testing.assert_allclose(
            float(score), model.score(features, truth, sample_weight=weights),
            rtol=0, atol=1e-15,
        )
    assert next(output, None) is None
    print("PASS exact Int64 classes and predictions and weighted scores for five typed SVM paths")


if __name__ == "__main__":
    main()
