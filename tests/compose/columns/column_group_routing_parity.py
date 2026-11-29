"""Compare mixed ColumnTransformer group routing with pinned scikit-learn."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "families/preprocessing/tests/parity")]
import compose_parity_io as io
from overlay import activate

sklearn = activate()
from sklearn.base import BaseEstimator
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

COMPOSE = "sklearn/compose/_column_transformer.py"
IMPUTE = "sklearn/impute/_base.py"
io.verify_reference([
    COMPOSE, IMPUTE, "sklearn/preprocessing/_target_encoder.py",
    "sklearn/model_selection/_split.py", "sklearn/pipeline.py",
    "sklearn/preprocessing/_data.py", "sklearn/preprocessing/_encoders.py",
])
# Load these directly to avoid unrelated wheel extensions imported by the packages.
SimpleImputer = io.load_pinned(IMPUTE).SimpleImputer
ColumnTransformer = io.load_pinned(COMPOSE).ColumnTransformer
io.pinned_code(ColumnTransformer.fit_transform, COMPOSE)
io.pinned_code(SimpleImputer.fit, IMPUTE)


class CopyProbe(BaseEstimator):
    """Expose the routed copy flag in one cell of the numeric branch."""

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X, copy=None):
        output = X.copy()
        if copy is not None:
            output.flat[1] = 10.0 if copy else -10.0
        return output

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

    def set_output(self, *, transform=None):
        return self


def main():
    train = pd.DataFrame({
        "count": [-4, 0, 7, 0, 13, 3],
        "age": [10.0, np.nan, 30.0, 40.0, 20.0, 50.0],
        "color": ["red", "blue", "red", "amber", "blue", "amber"],
    })
    test = pd.DataFrame({
        "age": [35.0, np.nan, 15.0],
        "color": ["green", None, "red"],
        "count": [0, -4, 13],
    })
    target = np.array([0., 3., 5., 11., 8., 2.])
    groups = np.repeat(["g0", "g1", "g2"], 2)
    weights = np.arange(1.0, 7.0)
    with sklearn.config_context(enable_metadata_routing=True):
        scaler = StandardScaler().set_fit_request(sample_weight="scale_weight")
        probe = CopyProbe().set_transform_request(copy="branch_copy")
        model = ColumnTransformer([
            # Pinned Pipeline routes a fit-only probe through the intermediate fit/transform path.
            ("num", make_pipeline(SimpleImputer(strategy="median"), scaler, probe, "passthrough"), ["count", "age"]),
            ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
            ("target", TargetEncoder(target_type="continuous", cv=GroupKFold(3), smooth=1.0), ["color"]),
        ])
        training = model.fit_transform(train, target, groups=groups)
        inference = model.transform(test)
        assert np.all(training[:, -1] != model.transform(train)[:, -1])
        model.fit(train, target, groups=groups)
        np.testing.assert_array_equal(model.transform(test), inference)
        joint_false = model.fit_transform(train, target, groups=groups, scale_weight=weights, branch_copy=False)
        joint_true = model.fit_transform(train, target, groups=groups, scale_weight=weights, branch_copy=True)
        np.testing.assert_array_equal(joint_false[:, -1], training[:, -1])
        assert not np.allclose(joint_false[:, 0], training[:, 0])
        assert joint_false[0, 1] == -10.0 and joint_true[0, 1] == 10.0
        model.fit(train, target, groups=groups, scale_weight=weights, branch_copy=True)
        joint_inference = model.transform(test)

    output = io.run(ROOT, ROOT / "builds/tests/compose/columns/column_group_routing", capture=True).stdout
    actual = io.parse_results(output)["column_group_routing"]
    expected = dict.fromkeys(("parallel", "serial", "adapter_dense", "default", "configured"), training)
    expected.update(dict.fromkeys(("inference", "after_invalid_groups", "after_fit"), inference))
    expected.update({
        "joint_parallel_false": joint_false,
        "joint_serial_true": joint_true,
        "joint_configured_false": joint_false,
        "joint_inference": joint_inference,
        "joint_after_invalid": joint_inference,
    })
    assert actual.keys() == expected.keys()
    max_error = 0.0
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name][:, 2:5], values[:, 2:5])
        # Scaling and smoothed category means use floating-point reductions.
        max_error = max(max_error, io.close(actual[name], values, 1e-12, 1e-12, name))
    names = [line.removeprefix("name|") for line in output.splitlines() if line.startswith("name|")]
    spans = {
        name: slice(int(start), int(stop))
        for _, name, start, stop in
        (line.split("|") for line in output.splitlines() if line.startswith("span|"))
    }
    assert names == model.get_feature_names_out().tolist(), names
    assert spans == model.output_indices_, spans
    print(f"Grouped mixed-column parity passed for {len(expected)} outputs (maximum error {max_error:.3g})")


if __name__ == "__main__":
    main()
