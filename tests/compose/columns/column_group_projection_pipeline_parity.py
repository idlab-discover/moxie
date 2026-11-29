"""Compare mixed-table training projections through a transformer-only pipeline."""
import numpy as np
import pandas as pd
from column_group_routing_parity import (
    ROOT, ColumnTransformer, GroupKFold, OneHotEncoder, SimpleImputer, StandardScaler,
    TargetEncoder, io, sklearn,
)


PIPELINE = "sklearn/pipeline.py"


def main():
    make_pipeline = io.load_pinned(PIPELINE).make_pipeline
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
    pipe = make_pipeline("passthrough", "passthrough", columns)
    io.pinned_code(pipe.fit, PIPELINE)
    io.pinned_code(pipe.fit_transform, PIPELINE)
    with sklearn.config_context(enable_metadata_routing=True):
        dense = pipe.fit_transform(train, y, groups=groups)
        inference = pipe.transform(test)
        training_inference = pipe.transform(train)
        assert np.all(dense[:, -1] != training_inference[:, -1])
        with np.testing.assert_raises(TypeError):
            pipe.fit_transform(train, y, unknown=groups)
        with np.testing.assert_raises(ValueError):
            pipe.fit_transform(train, y, groups=groups[:2])
        labeled = pipe.set_output(transform="pandas").fit_transform(train, y, groups=groups)
        cloned = sklearn.base.clone(pipe).fit_transform(train, y, groups=groups)
        terminal_fit = sklearn.base.clone(pipe).fit(train, y, groups=groups).transform(test)

        # Keep the intermediate positional, as in the native pipeline. Cloning
        # retains set_output, so explicitly restore the default before nesting.
        prefix = sklearn.base.clone(pipe).set_output(transform="default")
        prefix_pipe = make_pipeline(prefix, StandardScaler())
        prefix_fit = sklearn.base.clone(prefix_pipe).fit(train, y, groups=groups).transform(test)
        prefix_dense = prefix_pipe.fit_transform(train, y, groups=groups)
        prefix_inference = prefix_pipe.transform(test)
        fitted_on_full_data = StandardScaler().fit_transform(prefix.transform(train))
        assert not np.allclose(prefix_dense[:, -1], fitted_on_full_data[:, -1])
        # Only configure the final step to label the positional intermediate.
        prefix_pipe[-1].set_output(transform="pandas")
        prefix_labeled = prefix_pipe.fit_transform(train, y, groups=groups)
        assert prefix_labeled.columns.tolist() == [f"x{i}" for i in range(dense.shape[1])]

    binary = ROOT / "builds/tests/compose/columns/column_group_projection_pipeline"
    output = io.run(ROOT, binary, capture=True).stdout
    actual = io.parse_results(output)["column_group_projection_pipeline"]
    expected = {
        "labeled": labeled.to_numpy(),
        "inference": inference,
        "training_inference": training_inference,
        "after_invalid": inference,
        "default": dense,
        "configured": labeled.to_numpy(),
        "dense": dense,
        "clone": cloned.to_numpy(),
        "terminal_fit": terminal_fit.to_numpy(),
        "prefix_dense": prefix_dense,
        "prefix_inference": prefix_inference,
        "prefix_labeled": prefix_labeled.to_numpy(),
        "prefix_default": prefix_dense,
        "prefix_configured": prefix_labeled.to_numpy(),
        "prefix_after_invalid": prefix_inference,
        "prefix_fit": prefix_fit,
        "prefix_fit_after_invalid": prefix_fit,
    }
    assert actual.keys() == expected.keys()
    np.testing.assert_array_equal(actual["after_invalid"], actual["inference"])
    np.testing.assert_array_equal(actual["prefix_after_invalid"], actual["prefix_inference"])
    np.testing.assert_array_equal(actual["prefix_fit_after_invalid"], actual["prefix_fit"])
    names = [line.removeprefix("name|") for line in output.splitlines() if line.startswith("name|")]
    spans = {
        name: slice(int(start), int(stop))
        for _, name, start, stop in
        (line.split("|") for line in output.splitlines() if line.startswith("span|"))
    }
    assert names == labeled.columns.tolist() == pipe.get_feature_names_out().tolist()
    assert spans == columns.output_indices_
    max_error = 0.0
    for name, values in expected.items():
        if not name.startswith("prefix_"):
            np.testing.assert_array_equal(actual[name][:, spans["onehot"]], values[:, spans["onehot"]])
        # Numeric scaling and smoothed category means use floating-point reductions.
        max_error = max(max_error, io.close(actual[name], values, 1e-12, 1e-12, name))
    print(f"Grouped mixed-table training projection parity passed for {len(expected)} outputs "
          f"(maximum error {max_error:.3g})")


if __name__ == "__main__":
    main()
