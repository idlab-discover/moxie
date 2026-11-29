"""Compare the three-argument PCR factory to the pinned scikit-learn sources."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from sklearn.utils import _array_api

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import compose_parity_io as io

pipeline = io.load_pinned("sklearn/pipeline.py")
scalers = io.load_pinned("sklearn/preprocessing/_data.py")
linear = io.load_pinned("sklearn/linear_model/_base.py")
array_api = io.load_pinned("sklearn/utils/_array_api.py")
with patch.multiple(_array_api, create=True, _cov=array_api._cov,
                    _add_to_diagonal=array_api._add_to_diagonal):
    io.load_pinned("sklearn/decomposition/_base.py", register=True)
    pca = io.load_pinned("sklearn/decomposition/_pca.py")
io.pinned_code(pipeline.make_pipeline, "sklearn/pipeline.py")
io.pinned_code(scalers.StandardScaler.fit, "sklearn/preprocessing/_data.py")
io.pinned_code(pca.PCA.fit_transform, "sklearn/decomposition/_pca.py")
io.pinned_code(linear.LinearRegression.fit, "sklearn/linear_model/_base.py")

binary = (
    Path(sys.argv[1]).resolve() if len(sys.argv) > 1
    else ROOT / "builds/tests/pipeline/three_step_parity_driver"
)
fixture = binary.with_suffix(".txt")
rng = np.random.RandomState(2718)
samples = rng.normal(size=(30, 5)) * [1, 2, 3, 4, 5]
targets = samples @ [0.4, -0.2, 0.5, 0.1, -0.3]
cases = {}
for dtype in (np.float32, np.float64):
    X = samples[:24].astype(dtype)
    y = targets[:24].astype(dtype)
    query = samples[24:].astype(dtype)
    cases[str(X.dtype)] = {"X": X, "y": y, "query": query}
fixture.write_text("\n".join(
    io.case_line(name, arrays["X"].dtype.itemsize * 8, {}, arrays)
    for name, arrays in cases.items()
) + "\n")

output = io.run(ROOT, binary, fixture, capture=True).stdout
actual = io.parse_results(output)
assert actual.keys() == cases.keys()
names = {
    (kind, case): step_names
    for kind, case, *step_names in (
        line.split() for line in output.splitlines() if line.startswith(("names ", "duplicates "))
    )
}
for case, arrays in cases.items():
    X, y, query = (arrays[key] for key in ("X", "y", "query"))
    reference = pipeline.make_pipeline(
        scalers.StandardScaler(), pca.PCA(n_components=2, svd_solver="full"), linear.LinearRegression(),
    ).fit(X, y)
    fresh = pipeline.clone(reference).set_params(pca__n_components=1).fit(X, y)
    duplicate = pipeline.make_pipeline(
        scalers.StandardScaler(), scalers.StandardScaler(), linear.LinearRegression(),
    )
    assert names["names", case] == list(reference.named_steps)
    assert names["duplicates", case] == list(duplicate.named_steps)
    assert actual[case]["width"] == reference.n_features_in_
    prediction = reference.predict(query)
    assert prediction.dtype == X.dtype
    # PCA and least squares use different factorization kernels.
    tol = 3e-4 if X.dtype == np.float32 else 2e-8
    for key, expected in {
        "predict": prediction, "refit_predict": fresh.predict(query), "score": reference.score(X, y),
    }.items():
        io.close(actual[case][key], expected, tol, tol, f"{case} {key}")

print(f"PASS: three-step PCR predictions, score, refit, names and width across both dtypes against sklearn {io.REVISION}")
