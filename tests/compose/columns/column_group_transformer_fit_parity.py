"""Compare joint mixed-table routing through transformer-only Pipeline.fit."""
import numpy as np
import pandas as pd
from column_group_routing_parity import (
    ROOT, ColumnTransformer, CopyProbe, GroupKFold, OneHotEncoder, SimpleImputer,
    StandardScaler, TargetEncoder, io, sklearn,
)


def main():
    pipeline_source = "sklearn/pipeline.py"
    make_pipeline = io.load_pinned(pipeline_source).make_pipeline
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
    with sklearn.config_context(enable_metadata_routing=True):
        scaler = StandardScaler().set_fit_request(sample_weight="scale_weight")
        probe = CopyProbe().set_transform_request(copy="branch_copy")
        numeric = make_pipeline(SimpleImputer(strategy="median"), scaler, probe, "passthrough")
        columns = ColumnTransformer([
            ("num", numeric, ["count", "age"]),
            ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["color"]),
            ("target", TargetEncoder(target_type="continuous", cv=GroupKFold(3), smooth=1.0), ["color"]),
        ])
        final = StandardScaler().set_fit_request(sample_weight="final_weight")
        pipe = make_pipeline(columns, final)
        io.pinned_code(pipe.fit, pipeline_source)
        grouped = pipe.fit(train, y, groups=groups).transform(test)
        weighted = dict(groups=groups, scale_weight=np.arange(1., 7.), final_weight=np.arange(6., 0., -1.))
        with_weights = pipe.fit(train, y, **weighted).transform(test)
        copy_false = pipe.fit(train, y, branch_copy=False, **weighted).transform(test)
        copy_true = pipe.fit(train, y, branch_copy=True, **weighted).transform(test)
        full_data = StandardScaler().fit(columns.transform(train), sample_weight=weighted["final_weight"])
        assert not np.isclose(final.mean_[-1], full_data.mean_[-1])
        assert not np.allclose(grouped, with_weights)
        assert not np.allclose(copy_false, copy_true)
        cloned = sklearn.base.clone(pipe).fit(train, y, branch_copy=True, **weighted).transform(test)

    binary = ROOT / "builds/tests/compose/columns/column_group_transformer_fit"
    actual = io.parse_results(io.run(ROOT, binary, capture=True).stdout)["column_group_transformer_fit"]
    expected = {
        "grouped": grouped,
        "empty_weights": grouped,
        "weighted": with_weights,
        "copy_false": copy_false,
        "copy_true": copy_true,
        "after_invalid": copy_true,
        "clone": cloned,
    }
    assert actual.keys() == expected.keys()
    np.testing.assert_array_equal(actual["empty_weights"], actual["grouped"])
    np.testing.assert_array_equal(actual["after_invalid"], actual["copy_true"])
    # Weighted scaling and smoothed category means use Float64 reductions.
    error = max(io.close(actual[name], values, 1e-12, 1e-12, name)
                for name, values in expected.items())
    print(f"Grouped mixed-table transformer fit parity passed for {len(expected)} outputs "
          f"(maximum error {error:.3g})")


if __name__ == "__main__":
    main()
