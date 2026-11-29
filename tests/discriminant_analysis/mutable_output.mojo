"""Check borrowed and mutable queries through frozen PLS and LDA."""

from numojo import NDArray, Shape, zeros
from std.testing import assert_equal, assert_raises
from moxie.compose import ColumnTable
from moxie.cross_decomposition import PLSRegression
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.frozen import FrozenEstimator
from moxie.pipeline import FeatureUnion, Pipeline, UnionPair, UnionSentinel, union_step
from moxie.preprocessing import StandardScaler

from composition import blobs, labels, same


def check_projection[dtype: DType]() raises:
    # PLS projects to Float64 for either query dtype.
    comptime Array = NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    var x = blobs[dtype](45, 4)
    var query = blobs[dtype](7, 4, offset=45)
    var before = query.copy()
    var target = zeros[dtype](Shape(45))
    for row in range(45):
        target.unsafe_set(row, x.item(row, 0))
    var pls = PLSRegression[dtype](1, scale=False)
    _ = pls.set_transform_request(copy=String("pls_copy"))
    _ = pls.fit(x, target)
    var scaler = StandardScaler[dtype]()
    _ = scaler.set_transform_request(copy=String("scale_copy"))
    var scaled = scaler.fit_transform(x)
    var projected = pls.transform(scaled)
    var lda = LinearDiscriminantAnalysis[DType.float64](n_components=1)
    _ = lda.fit(projected, labels(45))
    var tail = Pipeline(FrozenEstimator(pls^), lda^)
    var pipe = Pipeline(scaler^, tail^)
    var wrong_width = blobs[dtype](7, 3, offset=45)
    with assert_raises(contains="TypeError: Pipeline.transform_output"):
        _ = pipe.transform_output(wrong_width, metadata={"pls_copy": False, "unknown": True})
    with assert_raises(contains="TypeError: Pipeline.transform_table"):
        _ = pipe.transform_table(
            wrong_width, metadata={"pls_copy": False, "unknown": True}
        )
    var expected = pipe.transform(query)
    var expected_first = pipe.estimator.transform(query)
    same(pipe.transform_table(query, metadata=Dict[String, Bool]()).values(), expected)
    var inplace_query = before.copy()
    var empty = Dict[String, Bool]()
    var table_without_metadata = pipe.estimator.transform_table_inplace(
        inplace_query, metadata=empty,
    )
    same(table_without_metadata.values(), expected_first)
    same(inplace_query, before)
    var output_without_metadata = pipe.estimator.transform_output_inplace(
        inplace_query, metadata=empty,
    )
    same(output_without_metadata[Array], expected_first)
    same(inplace_query, before)
    var invalid = {"pls_copy": False, "unknown": True}
    with assert_raises(contains="TypeError: Pipeline.transform_table_inplace"):
        _ = pipe.estimator.transform_table_inplace(inplace_query, metadata=invalid)
    same(inplace_query, before)
    with assert_raises(contains="TypeError: Pipeline.transform_output_inplace"):
        _ = pipe.estimator.transform_output_inplace(inplace_query, metadata=invalid)
    same(inplace_query, before)
    for copy in [True, False]:
        var metadata = {"scale_copy": True, "pls_copy": copy}
        _ = pipe.set_output(transform="default")
        var dense = pipe.transform_output(query, metadata=metadata)
        same(dense[Array], expected)
        var table = pipe.transform_table(query, metadata=metadata)
        same(table.values(), expected)
        var first_metadata = {"pls_copy": copy}
        var first_dense = pipe.estimator.transform_output(query, metadata=first_metadata)
        same(first_dense[Array], expected_first)
        var first_table = pipe.estimator.transform_table(query, metadata=first_metadata)
        same(first_table.values(), expected_first)
        var expected_query = before.copy()
        _ = pipe.estimator.transformer.transform(expected_query, copy=copy)
        inplace_query = before.copy()
        var inplace_table = pipe.estimator.transform_table_inplace(
            inplace_query, metadata=first_metadata,
        )
        same(inplace_table.values(), expected_first)
        same(inplace_query, expected_query)
        assert_equal(inplace_table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(inplace_table.schema().dtypes, ["float64"])
        inplace_query = before.copy()
        var inplace_dense = pipe.estimator.transform_output_inplace(
            inplace_query, metadata=first_metadata,
        )
        same(inplace_dense[Array], expected_first)
        same(inplace_query, expected_query)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(table.schema().dtypes, ["float64"])
        same(query, before)
        _ = pipe.set_output(transform="table")
        var labeled = pipe.transform_output(query, metadata=metadata)
        same(labeled[Table].values(), expected)
        var first_labeled = pipe.estimator.transform_output(query, metadata=first_metadata)
        same(first_labeled[Table].values(), expected_first)
        inplace_query = before.copy()
        var inplace_output = pipe.estimator.transform_output_inplace(
            inplace_query, metadata=first_metadata,
        )
        same(inplace_output[Table].values(), expected_first)
        same(inplace_query, expected_query)
        assert_equal(inplace_output[Table].schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(inplace_output[Table].schema().dtypes, ["float64"])
        assert_equal(first_labeled[Table].schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(labeled[Table].schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(labeled[Table].schema().dtypes, ["float64"])
        same(query, before)
        ref values = labeled[Table].values()
        ref table_values = table.values()
        ref first_output_values = first_labeled[Table].values()
        ref first_table_values = first_table.values()
        ref inplace_output_values = inplace_output[Table].values()
        ref inplace_table_values = inplace_table.values()
        for row in range(values.shape[0]):
            print("mutable_prefix_output", String(dtype), Int(copy), values.item(row, 0))
            print("mutable_prefix_table", String(dtype), Int(copy), table_values.item(row, 0))
            print("first_mutable_prefix_output", String(dtype), Int(copy), first_output_values.item(row, 0))
            print("first_mutable_prefix_table", String(dtype), Int(copy), first_table_values.item(row, 0))
            print("first_inplace_output", String(dtype), Int(copy), inplace_output_values.item(row, 0))
            print("first_inplace_table", String(dtype), Int(copy), inplace_table_values.item(row, 0))
            for column in range(inplace_query.shape[1]):
                print("first_inplace_query", String(dtype), Int(copy), inplace_query.item(row, column))


def check_union_projection() raises:
    # Every union branch must match the Float64 output dtype of PLS.
    comptime Array = NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    var x = blobs[DType.float64](45, 4)
    var query = blobs[DType.float64](7, 4, offset=45)
    var before = query.copy()
    var target = zeros[DType.float64](Shape(45))
    for row in range(45):
        target.unsafe_set(row, x.item(row, 0))
    var pls = PLSRegression[DType.float64](1, scale=False)
    _ = pls.set_transform_request(copy="pls_copy").fit(x, target)
    var union = FeatureUnion[target_type=List[Int]](UnionPair(
        union_step("projection", FrozenEstimator(pls^)),
        UnionSentinel("raw"),
    ))
    var training_before = x.copy()
    var y = labels(45)
    _ = union.fit(x)
    var features = union.transform(x)
    var lda = LinearDiscriminantAnalysis[](n_components=1)
    var expected_training = lda.fit_transform(features, y.copy())
    var pipe = Pipeline(union^, LinearDiscriminantAnalysis[](n_components=1))
    with assert_raises(contains="TypeError: Pipeline.fit_transform_output"):
        _ = pipe.fit_transform_output(x, y.copy(), metadata={"unknown": True})
    with assert_raises(contains="NotFittedError"):
        _ = pipe.estimator.predict(features)
    var unfitted = FeatureUnion[target_type=List[Int]](
        union_step("projection", FrozenEstimator(PLSRegression[DType.float64](1))),
    )
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.fit(x, y.copy())
    for flag in [-1, 0, 1]:
        var metadata = Dict[String, Bool]()
        if flag >= 0:
            metadata["pls_copy"] = Bool(flag)
        _ = pipe.fit(x, y, metadata=metadata)
        var separate = pipe.transform(x)
        var dense = pipe.fit_transform(x, y.copy(), metadata=metadata)
        var table = pipe.fit_transform_table(x, y.copy(), metadata=metadata)
        _ = pipe.set_output(transform="default")
        var selected_dense = pipe.fit_transform_output(x, y.copy(), metadata=metadata)
        _ = pipe.set_output(transform="table")
        var selected_table = pipe.fit_transform_output(x, y.copy(), metadata=metadata)
        same(separate, expected_training)
        same(dense, expected_training)
        same(table.values(), expected_training)
        same(selected_dense[Array], expected_training)
        same(selected_table[Table].values(), expected_training)
        assert_equal(pipe.estimator.get_classes(), [0, 1, 2])
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(selected_table[Table].schema().names, table.schema().names)
        same(x, training_before)
        for row in range(x.shape[0]):
            print("union_lda_training", flag, separate.item(row, 0), dense.item(row, 0),
                  table.values().item(row, 0), selected_dense[Array].item(row, 0),
                  selected_table[Table].values().item(row, 0))
    print("PASS: supervised FeatureUnion training with frozen PLS and LDA class labels")
    var expected = pipe.transform(query)

    var invalid = {"pls_copy": False, "unknown": True}
    with assert_raises(contains="TypeError: Pipeline.transform_output_inplace"):
        _ = pipe.transform_output_inplace(query, metadata=invalid)
    same(query, before)

    for copy in [True, False]:
        var metadata = {"pls_copy": copy}
        same(pipe.transform(query, metadata=metadata), expected)
        var table = pipe.transform_table(query, metadata=metadata)
        var inplace_table = pipe.transform_table_inplace(query, metadata=metadata)
        same(table.values(), expected)
        same(inplace_table.values(), expected)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(inplace_table.schema().names, table.schema().names)
        assert_equal(inplace_table.schema().dtypes, ["float64"])
        _ = pipe.set_output(transform="default")
        same(pipe.transform_output(query, metadata=metadata)[Array], expected)
        same(pipe.transform_output_inplace(query, metadata=metadata)[Array], expected)
        _ = pipe.set_output(transform="table")
        var output = pipe.transform_output(query, metadata=metadata)
        var inplace_output = pipe.transform_output_inplace(query, metadata=metadata)
        same(output[Table].values(), expected)
        same(inplace_output[Table].values(), expected)
        assert_equal(output[Table].schema().names, table.schema().names)
        assert_equal(inplace_output[Table].schema().names, table.schema().names)
        same(query, before)
        ref values = inplace_output[Table].values()
        for row in range(values.shape[0]):
            print("union_lda_projection", Int(copy), values.item(row, 0))


def check_training_output[dtype: DType]() raises:
    comptime Array = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var train = blobs[dtype](45, 4)
    var before = train.copy()
    var y = labels(45)
    var first = StandardScaler[dtype](with_std=False)
    _ = first.set_transform_request(copy="center_copy")
    _ = first.fit(train)
    var centered = first.transform(train)
    var second = StandardScaler[dtype](with_mean=False)
    _ = second.set_transform_request(copy="scale_copy")
    _ = second.fit(centered)
    var pipe = Pipeline(
        FrozenEstimator(first^),
        Pipeline(FrozenEstimator(second^), LinearDiscriminantAnalysis[dtype](n_components=1)),
    )
    for copy in [True, False]:
        var metadata = {"center_copy": not copy, "scale_copy": copy}
        var expected = pipe.fit_transform(train, y.copy(), metadata=metadata)
        var table = pipe.fit_transform_table(train, y.copy(), metadata=metadata)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(table.schema().dtypes, [String(dtype)])
        same(table.values(), expected)
        _ = pipe.set_output(transform="default")
        var dense = pipe.fit_transform_output(train, y.copy(), metadata=metadata)
        same(dense[Array], expected)
        _ = pipe.set_output(transform="table")
        var selected = pipe.fit_transform_output(train, y.copy(), metadata=metadata)
        same(selected[Table].values(), expected)
        assert_equal(selected[Table].schema().names, table.schema().names)
        assert_equal(selected[Table].schema().dtypes, table.schema().dtypes)
        same(train, before)
        for row in range(train.shape[0]):
            print("training_copy_output", String(dtype), Int(copy),
                  table.values().item(row, 0), dense[Array].item(row, 0),
                  selected[Table].values().item(row, 0))


def check_frozen_pls_training[dtype: DType]() raises:
    comptime Array = NDArray[DType.float64]
    comptime Table = ColumnTable[DType.float64]
    var train = blobs[dtype](45, 4)
    var before = train.copy()
    var y = labels(45)
    var target = zeros[dtype](Shape(45))
    for row in range(45):
        target.unsafe_set(row, train.item(row, 0))

    var pls = PLSRegression[dtype](1, scale=False)
    _ = pls.set_transform_request(copy="pls_copy")
    _ = pls.fit(train, target)
    var projected = pls.transform(train)
    var lda = LinearDiscriminantAnalysis[DType.float64](n_components=1)
    var expected = lda.fit_transform(projected, y.copy())
    var pipe = Pipeline(
        FrozenEstimator(pls^), LinearDiscriminantAnalysis[DType.float64](n_components=1),
    )
    with assert_raises(contains="TypeError: Pipeline.fit_transform"):
        _ = pipe.fit_transform(train, y.copy(), metadata={"unknown": False})
    with assert_raises(contains="NotFittedError"):
        _ = pipe.estimator.predict(projected)

    var unfitted = Pipeline(
        FrozenEstimator(PLSRegression[dtype](1, scale=False)),
        LinearDiscriminantAnalysis[DType.float64](n_components=1),
    )
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.fit(train, y)

    # The numeric PLS target is unrelated to the class labels used for LDA.
    for flag in [-1, 0, 1]:
        var metadata = Dict[String, Bool]()
        if flag >= 0:
            metadata["pls_copy"] = Bool(flag)
        _ = pipe.fit(train, y, metadata=metadata)
        var separate = pipe.transform(train)
        var dense = pipe.fit_transform(train, y.copy(), metadata=metadata)
        var table = pipe.fit_transform_table(train, y.copy(), metadata=metadata)
        _ = pipe.set_output(transform="default")
        var dense_output = pipe.fit_transform_output(train, y.copy(), metadata=metadata)
        _ = pipe.set_output(transform="table")
        var table_output = pipe.fit_transform_output(train, y.copy(), metadata=metadata)
        same(separate, expected)
        same(dense, expected)
        same(table.values(), expected)
        same(dense_output[Array], expected)
        same(table_output[Table].values(), expected)
        assert_equal(table.schema().names, ["lineardiscriminantanalysis0"])
        assert_equal(table.schema().dtypes, ["float64"])
        assert_equal(table_output[Table].schema().names, table.schema().names)
        assert_equal(table_output[Table].schema().dtypes, table.schema().dtypes)
        same(train, before)
        same(pipe.transformer.transform(train), projected)
        for row in range(train.shape[0]):
            print("frozen_pls_training", String(dtype), flag,
                  separate.item(row, 0), dense.item(row, 0), table.values().item(row, 0),
                  dense_output[Array].item(row, 0), table_output[Table].values().item(row, 0))


def main() raises:
    check_projection[DType.float32]()
    check_projection[DType.float64]()
    check_union_projection()
    check_training_output[DType.float32]()
    check_training_output[DType.float64]()
    check_frozen_pls_training[DType.float32]()
    check_frozen_pls_training[DType.float64]()
    print("PASS: supervised training with frozen PLS and LDA class labels")
    print("PASS: nested copy routing for LDA training output")
    print("PASS: borrowed and in-place copy routing for LDA, including FeatureUnion")
