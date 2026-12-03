"""Compare cosine OPTICS with scikit-learn."""

from itertools import product
import warnings

import numpy as np
import sklearn
from sklearn.cluster import OPTICS

from parity import run


def main():
    rng = np.random.RandomState(82)
    cases = {
        "angular blobs": np.vstack([
            rng.normal(center, 0.15, (13, 3))
            for center in [(1, 0, 0), (-1, 1, 0), (0, -1, 2)]
        ]),
        "wide": rng.normal(size=(17, 19)),
        "zero, tiny, parallel and opposite rows": np.array([
            [0, 0], [1e-30, 0], [2, 0], [3, 0], [-4, 0], [0, 1], [0, 0]
        ]),
    }
    count = 0
    for dtype, name in product((np.float32, np.float64), cases):
        x = cases[name].astype(dtype)
        for algorithm, max_eps, method in product(
            ("auto", "brute"), (0.0, 0.5, 1.0, 2.0, np.inf), ("xi", "dbscan")
        ):
            config = dict(metric="cosine", min_samples=2, algorithm=algorithm,
                          max_eps=max_eps, cluster_method=method)
            if method == "dbscan":
                config["eps"] = min(max_eps, 0.3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                expected = OPTICS(**config).fit(x)
            actual = run(dtype, x, config)
            context = str((dtype.__name__, name, config))
            for key, attr in [
                ("LABEL", "labels_"), ("ORDER", "ordering_"), ("PRED", "predecessor_")
            ]:
                np.testing.assert_array_equal(actual[key], getattr(expected, attr), err_msg=context)
            for key, attr in [("CORE", "core_distances_"), ("REACH", "reachability_")]:
                np.testing.assert_allclose(
                    actual[key], getattr(expected, attr), rtol=2e-12, atol=2e-12,
                    err_msg=context,
                )
            if method == "xi":
                hierarchy = expected.cluster_hierarchy_.reshape(-1, 2)
                np.testing.assert_array_equal(actual["SHAPE"], hierarchy.shape, err_msg=context)
                np.testing.assert_array_equal(
                    actual.get("HIER", []), hierarchy.ravel(), err_msg=context
                )
            count += 1
    print(f"PASS: {count} cosine OPTICS configurations against scikit-learn {sklearn.__version__}")


if __name__ == "__main__":
    main()
