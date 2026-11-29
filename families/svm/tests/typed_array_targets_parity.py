"""Check exact typed SVM array labels against the pinned scikit-learn build."""

from pathlib import Path
import subprocess

import numpy as np
from pandas import DataFrame
from sklearn.linear_model import _base as linear_base
from sklearn.svm import LinearSVC, NuSVC, SVC, _base, _classes

from classifier_array_targets_parity import REFERENCE, REVISION, ROOT


def linear_kernel(X, Y):
    return X.astype(np.float64) @ Y.astype(np.float64).T


def check_labels(output, name, model, features, y, truth, weights, *, native_float=False):
    model.fit(features, y, sample_weight=weights)
    actual_name, low, high, score = next(output).split()
    assert actual_name == name

    def decode(value):
        if y.dtype == np.bool_:
            return {"False": False, "True": True}[value]
        return int(float(value)) if native_float else int(value)

    assert model.classes_.dtype == y.dtype
    assert [decode(low), decode(high)] == model.classes_.tolist()
    prediction = model.predict(features)
    assert prediction.dtype == y.dtype
    assert [decode(next(output)) for _ in y] == prediction.tolist()
    # Only Float64 division of integer weight sums can round.
    np.testing.assert_allclose(
        float(score), model.score(features, truth, sample_weight=weights),
        rtol=0, atol=1e-15,
    )


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (_base, _classes, linear_base):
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

    native = subprocess.check_output(
        [ROOT / "builds/test_typed_array_targets"], cwd=ROOT, text=True
    )
    output = iter(native.splitlines())
    cases = (
        ("svc", SVC(kernel="linear", tol=1e-9), X64),
        ("nu-svc", NuSVC(kernel="linear", nu=0.25, tol=1e-9), frame),
        ("linear-svc", LinearSVC(dual=False, random_state=0, tol=1e-9), frame),
        ("svc-callable", SVC(kernel=linear_kernel, tol=1e-9), X),
        ("nu-svc-callable", NuSVC(kernel=linear_kernel, nu=0.25, tol=1e-9), X64),
    )
    for name, model, features in cases:
        check_labels(output, name, model, features, y, truth, weights)

    signed_exact = np.array([-(2**63)] * 4 + [2**53 + 2] * 4, dtype=np.int64)
    unsigned_exact = np.array([0] * 4 + [2**64 - 2048] * 4, dtype=np.uint64)
    check_labels(
        output, "svc-exact-int64", SVC(kernel="linear"), X64,
        signed_exact, signed_exact, None, native_float=True,
    )
    check_labels(
        output, "nu-svc-exact-uint64", NuSVC(kernel="linear", nu=0.25), frame,
        unsigned_exact, unsigned_exact, None, native_float=True,
    )

    discrete_cases = (
        (
            "svc-uint64", SVC(kernel="linear", tol=1e-9),
            X64, np.uint64, 2**63, 2**63 + 1,
        ),
        (
            "nu-svc-bool", NuSVC(kernel="linear", nu=0.25, tol=1e-9),
            frame, np.bool_, False, True,
        ),
        (
            "linear-svc-int16", LinearSVC(dual=False, random_state=0, tol=1e-9),
            X64, np.int16, -12, 25,
        ),
    )
    for name, model, features, dtype, low, high in discrete_cases:
        y = np.array([high] * 4 + [low] * 4, dtype=dtype)
        truth = y.copy()
        truth[1] = low
        check_labels(output, name, model, features, y, truth, weights)

    boolean = np.zeros(16, dtype=np.bool_)[::-2]
    boolean[:4] = True
    truth = boolean.copy()
    truth[1] = False
    for name, model, features in (
        ("svc-scalar-bool", SVC(kernel="linear", tol=1e-9), X64),
        ("nu-svc-scalar-bool", NuSVC(kernel="linear", nu=0.25, tol=1e-9), frame),
        ("linear-svc-scalar-bool", LinearSVC(dual=False, random_state=0, tol=1e-9), X64),
    ):
        check_labels(output, name, model, features, boolean, truth, weights)

    features = np.zeros((16, 4), dtype=np.float32)[7::-1, 1::2]
    features[:] = X
    y = np.repeat(np.array([2**63 + 1, 2**63], dtype=np.uint64), 4)
    truth = y.copy()
    truth[1] = y[-1]
    model = LinearSVC(dual=False, random_state=0, tol=1e-9)
    check_labels(output, "linear-svc-strided-float32", model, features, y, truth, weights)
    np.testing.assert_allclose(
        [float(next(output)) for _ in y],
        model.decision_function(features),
        rtol=2e-6, atol=2e-7,
    )

    assert next(output, None) is None
    print(
        "PASS typed and restored SVM labels including Boolean scalars, "
        "predictions, scores and strided LinearSVC margins"
    )


if __name__ == "__main__":
    main()
