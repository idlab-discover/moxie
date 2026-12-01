"""Check typed SVM calibration against the pinned scikit-learn reference."""

from collections import defaultdict
from pathlib import Path
import subprocess

import numpy as np
from sklearn import calibration, svm

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main():
    revision = subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True,
    ).strip()
    assert revision == REVISION, revision
    for module in (calibration, svm._base, svm._classes):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"])
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    row = np.arange(18)
    side = 2 * (row % 2) - 1
    X = np.column_stack(
        (1.5 * side + (row % 5 - 2) / 4, 0.75 * side + (row % 7 - 3) / 4, (row % 3 - 1) / 2)
    )
    boolean = row % 2 == 1
    ints = -2_000_000_000 + boolean.astype(np.int32)
    wide = np.uint64(2**63) + boolean.astype(np.uint64)
    row = np.arange(7)
    query = np.column_stack(((row - 3) / 2 + 0.125, (row % 3 - 1) / 4, row % 2 / 2))
    weights = row + 1
    boolean_truth = row >= 3
    int_truth = -2_000_000_000 + boolean_truth.astype(np.int32)
    wide_truth = np.uint64(2**63) + boolean_truth.astype(np.uint64)

    output = subprocess.check_output([ROOT / "builds/test_typed_calibration"], text=True)
    actual = defaultdict(list)
    for line in output.splitlines():
        name, metric, value = line.split()
        actual[name, metric].append(value)

    cases = (
        ("svc-bool", svm.SVC(kernel="linear", tol=1e-9, random_state=0), boolean, boolean_truth),
        ("nu-svc-int32", svm.NuSVC(kernel="linear", tol=1e-9, random_state=0), ints, int_truth),
        ("linear-svc-bool", svm.LinearSVC(C=0.7, dual=False, tol=1e-9, random_state=0),
         boolean, boolean_truth),
        ("svc-uint64", svm.SVC(kernel="linear", tol=1e-9, random_state=0), wide, wide_truth),
        ("nu-svc-uint64", svm.NuSVC(kernel="linear", tol=1e-9, random_state=0), wide, wide_truth),
        ("linear-svc-uint64", svm.LinearSVC(C=0.7, dual=False, tol=1e-9, random_state=0),
         wide, wide_truth),
    )
    for name, child, target, truth in cases:
        model = calibration.CalibratedClassifierCV(child, cv=3, ensemble=True).fit(X, target)
        for metric, expected in (("class", model.classes_), ("prediction", model.predict(query))):
            values = actual.pop((name, metric))
            if target.dtype == np.bool_:
                assert all(value in ("True", "False") for value in values), values
                parsed = np.array([value == "True" for value in values])
            else:
                parsed = np.array(values, dtype=target.dtype)
            np.testing.assert_array_equal(parsed, expected, strict=True, err_msg=name)
        np.testing.assert_allclose(
            np.array(actual.pop((name, "probability")), dtype=float),
            model.predict_proba(query).ravel(), rtol=2e-6, atol=2e-7, err_msg=name,
        )
        np.testing.assert_allclose(
            np.array(actual.pop((name, "score")), dtype=float),
            model.score(query, truth, sample_weight=weights), rtol=0, atol=1e-15, err_msg=name,
        )
    assert not actual, actual
    print("PASS pinned sklearn typed SVC, NuSVC and LinearSVC calibration, including adjacent UInt64 labels")


if __name__ == "__main__":
    main()
