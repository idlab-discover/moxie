"""Compare native centroid names with the scikit-learn feature-name helpers."""
import json
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.utils.validation import _generate_get_feature_names_out as generate

ROOT = Path(__file__).resolve().parent


def main():
    classes = {name.lower(): type(name, (), {})
               for name in ("KMeans", "MiniBatchKMeans", "BisectingKMeans")}
    output = subprocess.check_output(
        [str(ROOT / "builds/test_cluster_feature_names")], text=True
    )
    rows = output.splitlines()
    assert rows, "native test produced no feature names"
    offset = 0
    while offset < len(rows):
        prefix, count, _ = rows[offset].split()
        count = int(count)
        actual = []
        for line in rows[offset:offset + count]:
            row_prefix, row_count, name = line.split()
            assert row_prefix == prefix and int(row_count) == count
            actual.append(name)
        offset += count
        model = classes[prefix]()
        model.n_features_in_ = 2
        expected = generate(model, count)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(generate(model, count, ["a", "b"]), expected)
        for invalid in ([], ["a"], ["a", "b", "c"]):
            try:
                generate(model, count, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("sklearn accepted invalid input feature count")
    report = {
        "sklearn": sklearn.__version__,
        "native_name_checks": len(rows),
        "comparison": "exact strings, order and output count",
        "scope": "naming functions; native lifecycle tests cover fit, refit, clone and partial_fit",
    }
    (ROOT / "builds/feature-names-parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(rows)} exact centroid feature-name comparisons")


if __name__ == "__main__":
    main()
