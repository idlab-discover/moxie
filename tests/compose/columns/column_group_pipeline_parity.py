"""Compare a predictive mixed-table pipeline with grouped training to pinned sklearn."""
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
from column_group_routing_parity import (
    ROOT, ColumnTransformer, GroupKFold, OneHotEncoder, SimpleImputer, StandardScaler,
    TargetEncoder, io, sklearn,
)

PIPELINE = "sklearn/pipeline.py"
RIDGE = "sklearn/linear_model/_ridge.py"
LINEAR_BASE = "sklearn/linear_model/_base.py"


def main():
    io.verify_reference([PIPELINE, RIDGE, LINEAR_BASE])
    # Bypass the package initializer, which imports GLM extensions unrelated to Ridge.
    linear_model = ModuleType("sklearn.linear_model")
    linear_model.__path__ = [str(Path(sklearn.__file__).parent / "linear_model")]
    sys.modules[linear_model.__name__] = linear_model
    io.load_pinned(LINEAR_BASE, register=True)
    Ridge = io.load_pinned(RIDGE).Ridge
    make_pipeline = io.load_pinned(PIPELINE).make_pipeline
    io.pinned_code(Ridge.fit, RIDGE)
    io.pinned_code(make_pipeline, PIPELINE)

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
    y = np.array([0., 3., 5., 11., 8., 2.])
    groups = np.repeat(["g0", "g1", "g2"], 2)
    columns = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["count", "age"]),
        ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
        ("target", TargetEncoder(target_type="continuous", cv=GroupKFold(3), smooth=1.0), ["color"]),
    ])
    model = make_pipeline(columns, Ridge())
    io.pinned_code(model.fit, PIPELINE)
    with sklearn.config_context(enable_metadata_routing=True):
        model.fit(train, y, groups=groups)
        prediction = model.predict(test)
        inference = columns.transform(train)
        coefficients = model[-1].coef_.copy()
        # Fitting on full-data encodings would leak y and change the Ridge coefficients.
        full_data = Ridge().fit(inference, y)
        assert not np.allclose(coefficients, full_data.coef_)
        with np.testing.assert_raises(TypeError):
            model.fit(train, y, groups=groups, unknown=groups)
        with np.testing.assert_raises(ValueError):
            model.fit(train, y, groups=groups[:2])
        cloned = sklearn.base.clone(model).fit(train, y, groups=groups)
        refit = model.fit(train, 2 * y, groups=groups).predict(test)
    expected = {
        "prediction": prediction,
        "training_inference": inference,
        "coefficients": coefficients,
        "after_invalid": prediction,
        "clone": cloned.predict(test),
        "refit": refit,
    }

    binary = ROOT / "builds/tests/compose/columns/column_group_pipeline"
    output = io.run(ROOT, binary, capture=True).stdout
    actual = io.parse_results(output)["column_group_pipeline"]
    assert actual.keys() == expected.keys()
    np.testing.assert_array_equal(actual["training_inference"][:, 2:5], inference[:, 2:5])
    np.testing.assert_array_equal(actual["after_invalid"], actual["prediction"])
    names = [line.removeprefix("name|") for line in output.splitlines() if line.startswith("name|")]
    spans = {
        name: slice(int(start), int(stop))
        for _, name, start, stop in
        (line.split("|") for line in output.splitlines() if line.startswith("span|"))
    }
    assert names == columns.get_feature_names_out().tolist()
    assert spans == columns.output_indices_
    # Float64 reductions and the Ridge solve can round differently.
    error = max(io.close(actual[name], values, 1e-12, 1e-12, name)
                for name, values in expected.items())
    print(f"Grouped mixed-table pipeline parity passed for {len(expected)} outputs (maximum error {error:.3g})")


if __name__ == "__main__":
    main()
