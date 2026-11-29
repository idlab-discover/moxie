"""Check dense NuSVC multiclass composition against the pinned sklearn."""

from pathlib import Path
import subprocess

import numpy as np
from sklearn import multiclass
from sklearn.svm import NuSVC, _base, _classes
from sklearn.utils import get_tags


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parents[2] / "scikit-learn"
REVISION = "4358542a1bd39af2e7e1cbace8b9fed067473c5b"


def main():
    assert subprocess.check_output(
        ["git", "-C", REFERENCE, "rev-parse", "HEAD"], text=True
    ).strip() == REVISION
    for module in (multiclass, _base, _classes):
        source = Path(*module.__name__.split(".")).with_suffix(".py")
        expected = subprocess.check_output(
            ["git", "-C", REFERENCE, "show", f"{REVISION}:{source}"]
        )
        assert Path(module.__file__).read_bytes() == expected, module.__file__

    rows = np.arange(12)
    group = rows % 3
    X = np.column_stack((group * 4 + (rows // 3) / 4, group % 2 * 4 - (rows // 3) / 2))
    y = 7 * group - 3
    queries = np.arange(5)
    query = np.column_stack((queries * 2 + 0.125, queries % 2 * 3 - 0.25))
    linear = NuSVC(kernel="linear", nu=0.25, random_state=0, tol=1e-8)
    precomputed = NuSVC(kernel="precomputed", nu=0.25, random_state=0, tol=1e-8)
    assert not get_tags(linear).input_tags.pairwise
    assert get_tags(precomputed).input_tags.pairwise

    ovr = multiclass.OneVsRestClassifier(linear).fit(X, y)
    ovo = multiclass.OneVsOneClassifier(linear).fit(X, y)
    assert ovo.pairwise_indices_ is None
    gram_ovo = multiclass.OneVsOneClassifier(precomputed)
    with np.testing.assert_raises_regex(ValueError, "square"):
        gram_ovo.fit(X, y)
    gram_ovo.fit(X @ X.T, y)
    boolean = NuSVC(kernel="linear", nu=0.25, random_state=0, tol=1e-8)
    boolean.fit(X, y == -3)

    output = subprocess.check_output([ROOT / "builds/test_nu_svc_multiclass"], text=True)
    actual = np.array([int(line) for line in output.splitlines()])
    np.testing.assert_array_equal(
        actual,
        np.concatenate(
            (
                ovr.classes_, ovr.predict(query),
                ovo.classes_, ovo.predict(query),
                *gram_ovo.pairwise_indices_,
                gram_ovo.classes_, gram_ovo.predict(query @ X.T),
                boolean.predict(query),
                ovr.classes_, ovr.predict(query),
                ovo.classes_, ovo.predict(query),
            )
        ),
    )
    print("PASS pinned sklearn NuSVC Boolean predictions, OvR/OvO labels, and precomputed OvO pair indices")


if __name__ == "__main__":
    main()
