"""Cross decomposition inside clone, Pipeline, cross_val_score and GridSearchCV.

Every composed result is checked exactly against the same steps run by hand,
so composition adds no behavior of its own (sklearn's Pipeline/CV contract).
Scenarios: make_pipeline(StandardScaler(), PLSRegression(...)) predict/score/
feature names/input width in Float32 and Float64 (sklearn users scale before
PLS; plot_pcr_vs_pls fits the same regressor standalone), PLSCanonical and CCA
as pipeline regressors, a cloned pipeline with a typed nested set_params, and
default 5-fold cross_val_score and GridSearchCV with the estimator's own R^2
`score`. Each fold is checked exactly against a native manual fit. Feature names and the
`input_features` length check follow ClassNamePrefixFeaturesOutMixin.
"""
from numojo import Item, NDArray, Shape, zeros
from std.math import abs, cos, sin
from std.utils import Variant
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from moxie.base import ConfigurableTransformOutput, LabeledTransformer, clone
from moxie._feature_metadata import EstimatorClassName, FeatureNamesOut, InputFeatureCount
from moxie.compose import ColumnEntry, ColumnTable, make_column_transformer
from moxie.cross_decomposition import CrossDecompositionTransformer, PLSRegression, PLSCanonical, CCA, PLSSVD, TableProjection
from moxie.frozen import FrozenEstimator
from moxie.preprocessing import StandardScaler
from moxie.pipeline import Passthrough, make_pipeline
from moxie.model_selection import (
    DenseSupervisedAdapter,
    ErrorPolicy,
    GridSearchCV,
    KFold,
    cross_val_score,
    select_rows,
)

comptime Dense = NDArray[DType.float64]
comptime PLS = PLSRegression[DType.float64]


def data[dtype: DType](n: Int, p: Int) raises -> NDArray[dtype]:
    """Unevenly scaled, correlated columns with deterministic noise."""
    var x = zeros[dtype](Shape(n, p))
    for i in range(n):
        var latent = sin(Float64(i) * 0.37) * 2.0
        for j in range(p):
            var noise = sin(Float64(i * 31 + j * 17) * 12.9898) + 0.5 * cos(Float64(i * 7 + j) * 3.1)
            var v = latent * Float64(j % 3 + 1) + noise * Float64(j + 1) + 5.0 * Float64(j)
            x.unsafe_set(i * p + j, Scalar[dtype](v))
    return x^


def targets[dtype: DType](x: NDArray[dtype], q: Int) raises -> NDArray[dtype]:
    """(n,) when q == 0, else (n, q): linear in X plus deterministic noise."""
    var n = x.shape[0]
    var p = x.shape[1]
    var y = zeros[dtype](Shape(n)) if q == 0 else zeros[dtype](Shape(n, q))
    var cols = 1 if q == 0 else q
    for i in range(n):
        for t in range(cols):
            var v = 3.0 + Float64(t)
            for j in range(p):
                v += Float64(x.unsafe_get(i * p + j)) * Float64((j + t) % 4 - 1) * 0.5
            v += cos(Float64(i * 13 + t) * 1.7)
            y.unsafe_set(i * cols + t, Scalar[dtype](v))
    return y^


def same(a: Dense, b: Dense) raises:
    assert_equal(a.ndim, b.ndim)
    for axis in range(a.ndim):
        assert_equal(a.shape[axis], b.shape[axis])
    for k in range(a.size):
        assert_equal(a.unsafe_get(k), b.unsafe_get(k))


def scaled_pls[dtype: DType](q: Int) raises:
    var x = data[dtype](40, 5)
    var y = targets(x, q)
    var terminal = PLSRegression[dtype](n_components=2)
    _ = terminal.set_output(transform="table")
    var pipe = make_pipeline(StandardScaler[dtype](), terminal^)
    assert_equal(pipe.transformer_name, "standardscaler")
    assert_equal(pipe.estimator_name, "plsregression")
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(x)
    with assert_raises(contains="requires y"):
        _ = pipe.estimator.fit_transform_table(x)
    _ = pipe.fit(x, y)
    var scaler = StandardScaler[dtype]()
    var z = scaler.fit_transform(x)
    var pls = PLSRegression[dtype](n_components=2)
    _ = pls.fit(z, y)
    var zt = scaler.transform(x)
    same(pipe.predict(x), pls.predict(zt))
    var labeled = pipe.fit_transform_table(x, y.copy())
    same(labeled.values(), pls.transform(zt))
    comptime Table = ColumnTable[DType.float64]
    var configured = pipe.estimator.transform_output(zt)
    same(configured[Table].values(), labeled.values())
    var configured_training = pipe.set_output(transform="table").fit_transform_output(x, y.copy())
    same(configured_training[Table].values(), labeled.values())
    same(labeled.values(), pipe.transform_table(x).values())
    assert_equal(labeled.schema().names[0], "plsregression0")
    same(pipe.predict(x), pls.predict(zt))
    assert_equal(pipe.predict(x).ndim, 1 if q == 0 else 2)
    assert_equal(pipe.score(x, y), pls.score(zt, y))
    # sklearn: names come from the last step, the width from the first.
    var names = pipe.get_feature_names_out()
    assert_equal(len(names), 2)
    assert_equal(names[0], "plsregression0")
    assert_equal(names[1], "plsregression1")
    assert_equal(pls.get_n_features_in(), 5)
    var given = List[String]()
    for j in range(5):
        given.append("x" + String(j))
    assert_equal(pls.get_feature_names_out(given^)[1], "plsregression1")
    with assert_raises(contains="input_features should have length equal to number of features (5), got 1"):
        _ = pls.get_feature_names_out(List[String](["x0"]))


def canonical_regressors() raises:
    # PLSCanonical and CCA are RegressorMixin in sklearn too.
    var x = data[DType.float64](40, 4)
    var y = targets(x, 2)
    var can_pipe = make_pipeline(StandardScaler(), PLSCanonical(2, algorithm="svd"))
    var cca_pipe = make_pipeline(StandardScaler(), CCA(1))
    _ = can_pipe.fit(x, y)
    _ = cca_pipe.fit(x, y)
    var scaler = StandardScaler()
    var z = scaler.fit_transform(x)
    var can = PLSCanonical(2, algorithm="svd")
    var cca = CCA(1)
    _ = can.fit(z, y)
    _ = cca.fit(z, y)
    same(can_pipe.predict(x), can.predict(z))
    same(cca_pipe.predict(x), cca.predict(z))
    assert_equal(can_pipe.estimator_name, "plscanonical")
    assert_equal(cca_pipe.estimator_name, "cca")
    assert_equal(can_pipe.get_feature_names_out()[1], "plscanonical1")
    assert_equal(cca_pipe.get_feature_names_out()[0], "cca0")

    _ = cca_pipe.estimator.set_params(max_iter=1)
    _ = cca_pipe.fit(x, y)
    assert_equal(len(cca_pipe.estimator.fit_warnings), 1)
    assert_equal(cca_pipe.estimator.fit_warnings[0].category, "ConvergenceWarning")
    assert_equal(
        cca_pipe.estimator.fit_warnings[0].message,
        "Maximum number of iterations reached",
    )


def routed_projection_copy[dtype: DType]() raises:
    var x = data[dtype](53, 4)
    var y = targets(x, 0)
    var pipe = make_pipeline(
        StandardScaler[dtype](), StandardScaler[dtype](), PLSRegression[dtype](2),
    )
    _ = pipe.estimator.estimator.set_transform_request(copy=String("pls_copy"))
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform(x, metadata={"pls_copy": False})
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_output(x, metadata={"pls_copy": False})
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(x, metadata={"pls_copy": False})
    _ = pipe.fit(x, y)
    var original = x.copy()
    var expected = pipe.transform(x)
    same(pipe.transform(x, metadata={}), expected)
    same(pipe.transform_output(x, metadata={})[Dense], expected)
    same(pipe.transform_table(x, metadata={}).values(), expected)
    for copy in [False, True]:
        var routed = pipe.transform(x, metadata={"pls_copy": copy})
        same(routed, expected)
        var selected = pipe.transform_output(x, metadata={"pls_copy": copy})
        same(selected[Dense], routed)
        ref values = selected[Dense]
        for i in range(values.size):
            print("projection", "RoutedPLS_" + String(dtype) + "_" + String(copy), values.unsafe_get(i))

    _ = pipe.set_output(transform="table")
    _ = pipe.estimator.transformer.set_transform_request(copy=String("inner_copy"))
    var selected = pipe.transform_output(x, metadata={"inner_copy": True, "pls_copy": False})
    ref table = selected[ColumnTable[DType.float64]]
    assert_equal(table.schema().names, ["plsregression0", "plsregression1"])
    same(table.values(), expected)
    var labeled = pipe.transform_table(x, metadata={"inner_copy": True, "pls_copy": False})
    assert_equal(labeled.schema().names, table.schema().names)
    same(labeled.values(), expected)
    for i in range(expected.size):
        print("projection", "RoutedPLSOutput_" + String(dtype), table.values().unsafe_get(i))
        print("projection", "RoutedPLSLabeled_" + String(dtype), labeled.values().unsafe_get(i))

    # Validate the whole chain before applying any transform to a malformed input.
    var bad = zeros[dtype](Shape(53, 3))
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform(bad, metadata={"pls_copy": False, "unknown": True})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_output(bad, metadata={"pls_copy": False, "unknown": True})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_table(bad, metadata={"pls_copy": False, "unknown": True})
    _ = pipe.transformer.set_transform_request(copy=True)
    _ = pipe.estimator.transformer.set_transform_request(copy=True)
    _ = pipe.estimator.estimator.set_transform_request(copy=True)
    same(pipe.transform(x, metadata={"copy": False}), expected)
    var shared = pipe.transform_output(x, metadata={"copy": False})
    same(shared[ColumnTable[DType.float64]].values(), expected)
    same(pipe.transform_table(x, metadata={"copy": False}).values(), expected)
    _ = pipe.estimator.estimator.set_transform_request(copy=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform(bad, metadata={"copy": False})
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform_output(bad, metadata={"copy": False})
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform_table(bad, metadata={"copy": False})
    for i in range(x.size):
        assert_equal(x.unsafe_get(i), original.unsafe_get(i))


def routed_table_projection_copy() raises:
    var x = data[DType.float64](53, 4)
    var y = targets(x, 0)
    var pls = PLS(2)
    _ = pls.set_transform_request(copy=String("pls_copy"))
    var pipe = make_pipeline(StandardScaler(), (pls^).as_table_transformer())
    _ = pipe.fit(x, Optional(y^))
    var original = x.copy()
    var table = pipe.transform(x, metadata={"pls_copy": False})
    assert_equal(table.schema().names[0], "plsregression0")
    same(table.values(), pipe.transform(x).values())
    same(x, original)
    for i in range(table.values().size):
        print("projection", "RoutedPLSTable", table.values().unsafe_get(i))


def terminal_only_projection_copy() raises:
    var x = data[DType.float64](53, 4)
    var y = targets(x, 2)
    var pipe = make_pipeline(Passthrough[Dense](), CCA(2))
    _ = pipe.fit(x, y)
    _ = pipe.estimator.set_transform_request(copy=True)
    var selected = pipe.transform_output(x, metadata={"copy": False})
    same(selected[Dense], pipe.transform(x))
    var table = pipe.transform_table(x, metadata={"copy": False})
    assert_equal(table.schema().names, ["cca0", "cca1"])
    same(table.values(), selected[Dense])
    _ = pipe.estimator.set_transform_request(copy=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_output(x, metadata={"copy": False})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_table(x, metadata={"copy": False})


def nested_mutable_projection_prefix() raises:
    var x = data[DType.float64](53, 4)
    var y = targets(x, 0)
    var scaler = StandardScaler()
    var scaled = scaler.fit_transform(x)
    var prefix = PLS(2)
    _ = prefix.fit(scaled, y)
    var normalized = scaled.copy()
    _ = prefix.transform_inplace(normalized)
    _ = prefix.set_transform_request(copy="prefix_copy")
    _ = scaler.set_transform_request(copy="scaler_copy")
    var pipe = make_pipeline(scaler^, FrozenEstimator(prefix^), PLS(1))
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(x, metadata={"prefix_copy": False})
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table_inplace(x, metadata={"prefix_copy": False})
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_output_inplace(x, metadata={"prefix_copy": False})
    _ = pipe.fit(x, y)
    var original = x.copy()
    var expected = pipe.transform(x)
    _ = pipe.set_output(transform="table")
    _ = pipe.estimator.estimator.set_transform_request(copy="final_copy")
    comptime Table = ColumnTable[DType.float64]
    for copy in [False, True]:
        var metadata = {"scaler_copy": True, "prefix_copy": copy, "final_copy": not copy}
        var labeled = pipe.transform_table(x, metadata=metadata)
        assert_equal(labeled.schema().names, ["plsregression0"])
        same(labeled.values(), expected)
        var selected = pipe.transform_output(x, metadata=metadata)
        assert_equal(selected[Table].schema().names, labeled.schema().names)
        same(selected[Table].values(), labeled.values())
        for i in range(expected.size):
            print("projection", "MutablePrefixTable_" + String(copy), labeled.values().unsafe_get(i))
            print("projection", "MutablePrefixOutput_" + String(copy), selected[Table].values().unsafe_get(i))

    same(x, original)
    ref tail = pipe.estimator
    var first_expected = tail.transform(scaled)
    for copy in [False, True]:
        var metadata = {"prefix_copy": copy, "final_copy": not copy}
        var input_table = scaled.copy()
        var input_output = scaled.copy()
        same(tail.transform_table(scaled, metadata=metadata).values(), first_expected)
        var borrowed = tail.transform_output(scaled, metadata=metadata)
        same(borrowed[Table].values(), first_expected)
        var labeled = tail.transform_table_inplace(input_table, metadata=metadata)
        var selected = tail.transform_output_inplace(input_output, metadata=metadata)
        assert_equal(labeled.schema().names, ["plsregression0"])
        assert_equal(selected[Table].schema().names, labeled.schema().names)
        same(labeled.values(), first_expected)
        same(selected[Table].values(), first_expected)
        if copy:
            same(input_table, scaled)
        else:
            same(input_table, normalized)
        same(input_output, input_table)

        for i in range(first_expected.size):
            print("projection", "FirstPrefixTable_" + String(copy), labeled.values().unsafe_get(i))
            print("projection", "FirstPrefixOutput_" + String(copy), selected[Table].values().unsafe_get(i))
        for i in range(input_table.size):
            print("projection", "FirstPrefixInput_" + String(copy), input_table.unsafe_get(i))

    var unchanged = scaled.copy()
    var empty = Dict[String, Bool]()
    same(tail.transform_table_inplace(unchanged, metadata=empty).values(), first_expected)
    var empty_selected = tail.transform_output_inplace(unchanged, metadata=empty)
    same(empty_selected[Table].values(), first_expected)
    with assert_raises(contains="unexpected metadata keys"):
        _ = tail.transform_table_inplace(unchanged, metadata={"prefix_copy": False, "unknown": True})
    with assert_raises(contains="unexpected metadata keys"):
        _ = tail.transform_output_inplace(unchanged, metadata={"prefix_copy": False, "unknown": True})
    same(unchanged, scaled)

    var bad = zeros[DType.float64](Shape(53, 3))
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_table(bad, metadata={"prefix_copy": False, "unknown": True})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_output(bad, metadata={"prefix_copy": False, "unknown": True})


def aliased_pipeline_names() raises:
    var distinct = make_pipeline(PLSRegression(1), CCA(1))
    assert_equal(distinct.transformer_name, "plsregression")
    assert_equal(distinct.estimator_name, "cca")
    var repeated = make_pipeline(PLSRegression(1), PLSRegression(1))
    assert_equal(repeated.transformer_name, "plsregression-1")
    assert_equal(repeated.estimator_name, "plsregression-2")
    var svd = make_pipeline(PLSSVD(1), PLSRegression(1))
    assert_equal(svd.transformer_name, "plssvd")


def unfitted_and_plssvd() raises:
    var x = data[DType.float64](20, 3)
    var y = targets(x, 2)
    var reg = PLS(1)
    with assert_raises(contains="NotFittedError"):
        _ = reg.get_n_features_in()
    var svd = PLSSVD(2)
    with assert_raises(contains="NotFittedError"):
        _ = svd.get_n_features_in()
    with assert_raises(contains="NotFittedError"):
        _ = svd.get_feature_names_out()
    _ = svd.fit(x, y)
    assert_equal(svd.get_n_features_in(), 3)
    var names = svd.get_feature_names_out(List[String](["a", "b", "c"]))
    assert_equal(len(names), 2)
    assert_equal(names[1], "plssvd1")
    with assert_raises(contains="input_features should have length equal to number of features (3), got 2"):
        _ = svd.get_feature_names_out(List[String](["a", "b"]))


def cloned_pipeline() raises:
    var x = data[DType.float64](40, 5)
    var y = targets(x, 2)
    var pipe = make_pipeline(StandardScaler(), PLS(n_components=1))
    _ = pipe.fit(x, y)
    var fresh = clone(pipe)
    assert_false(fresh.estimator.__sklearn_is_fitted__())
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(x)
    # Typed nested set_params (sklearn: set_params(plsregression__n_components=3, plsregression__scale=False)).
    var params = fresh.get_params()
    params.estimator.n_components = 3
    params.estimator.scale = False
    _ = fresh.set_params(params)
    _ = fresh.fit(x, y)
    var scaler = StandardScaler()
    var z = scaler.fit_transform(x)
    var pls = PLS(n_components=3, scale=False)
    _ = pls.fit(z, y)
    same(fresh.predict(x), pls.predict(scaler.transform(x)))
    assert_equal(fresh.estimator.x_weights_.shape[1], 3)
    assert_equal(pipe.estimator.n_components, 1)
    assert_equal(pipe.estimator.x_weights_.shape[1], 1)


def configure_components[dtype: DType](
    mut estimator: PLSRegression[dtype], params: Dict[String, Int]
) raises:
    for name in params.keys():
        if name != "n_components":
            raise Error("Unexpected PLS parameter: " + name)
        _ = estimator.set_params(n_components=params[name])


def labeled_pipeline[
    E: CrossDecompositionTransformer & EstimatorClassName & FeatureNamesOut
        & InputFeatureCount & Copyable & Deinitable,
](var projection: TableProjection[E], name: String, outputs: Int) raises:
    var x = data[DType.float64](53, 4)
    var y = targets(x, outputs)
    var pipe = make_pipeline(StandardScaler(), projection^)
    assert_equal(pipe.estimator_name, name.lower())
    with assert_raises(contains="NotFittedError"):
        _ = pipe.estimator.transform(rebind[E.Input](x))
    with assert_raises(contains="requires y"):
        _ = pipe.fit(x, rebind[Optional[E.Target]](Optional[Dense](None)))
    var target = Optional[Dense](y^)
    var table = pipe.fit_transform(x, rebind[Optional[E.Target]](target))
    var schema = table.schema()
    ref names = schema.names
    assert_equal(table.rows(), x.shape[0])
    assert_equal(pipe.estimator.get_n_features_in(), x.shape[1])
    assert_equal(len(names), 2)
    assert_equal(names[0], name.lower() + "0")
    assert_equal(names[1], name.lower() + "1")
    var forwarded = pipe.get_feature_names_out()
    assert_equal(forwarded[0], names[0])
    assert_equal(forwarded[1], names[1])
    same(table.values(), pipe.transform(x).values())
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    ref values = table.values()
    for i in range(values.size):
        print("projection", name, values.unsafe_get(i))


def labeled_step[E: LabeledTransformer & Deinitable](
    var estimator: E, name: String, outputs: Int,
) raises:
    var x = data[DType.float64](53, 4)
    var y = targets(x, outputs)
    var scaler = StandardScaler()
    var scaled = scaler.fit_transform(x)
    var target = Optional[Dense](y^)
    var trained = estimator.fit_transform_table(
        rebind[E.Input](scaled), rebind[Optional[E.Target]](target),
    )
    var table = rebind_var[ColumnTable[DType.float64]](trained^)
    var projected = estimator.transform_table(rebind[E.Input](scaled))
    var inference = rebind_var[ColumnTable[DType.float64]](projected^)
    same(table.values(), inference.values())
    var schema = table.schema()
    ref names = schema.names
    assert_equal(names, List[String]([name.lower() + "0", name.lower() + "1"]))
    assert_equal(inference.schema().names, names)
    ref values = table.values()
    for i in range(values.size):
        print("projection", name + "Direct", values.unsafe_get(i))


def configured_pipeline[
    P: ConfigurableTransformOutput & Copyable & Deinitable,
](var pipe: P, name: String, outputs: Int) raises where P.Input == Dense and P.Target == Dense:
    comptime Table = ColumnTable[DType.float64]
    comptime Output = Variant[Dense, Table]
    var x = data[DType.float64](53, 4)
    var target = Optional(targets(x, outputs))
    var no_target = Optional[Dense]()
    ref input = rebind[P.Input](x)
    ref training_target = rebind[Optional[P.Target]](target)
    with assert_raises(contains="NotFittedError"):
        _ = rebind_var[Output](pipe.transform_output(input))
    with assert_raises(contains="requires y"):
        _ = rebind_var[Output](pipe.fit_transform_output(input, rebind[Optional[P.Target]](no_target)))
    assert_false(pipe.__sklearn_is_fitted__())

    var dense = rebind_var[Output](pipe.fit_transform_output(input, training_target))
    assert_true(dense.isa[Dense]())
    _ = pipe.set_output(transform="table").set_output()
    var table = rebind_var[Output](pipe.transform_output(input))
    assert_true(table.isa[Table]())
    same(table[Table].values(), dense[Dense])

    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    var training = rebind_var[Output](fresh.fit_transform_output(input, training_target))
    assert_true(training.isa[Table]())
    same(training[Table].values(), table[Table].values())
    var names: List[String] = [name.lower() + "0", name.lower() + "1"]
    assert_equal(training[Table].schema().names, names)
    assert_equal(table[Table].schema().names, names)
    ref values = training[Table].values()
    for i in range(values.size):
        print("projection", name + "Configured", values.unsafe_get(i))

    _ = fresh.set_output(transform="default")
    var reset = rebind_var[Output](fresh.transform_output(input))
    assert_true(reset.isa[Dense]())
    same(reset[Dense], dense[Dense])


def configured_plssvd() raises:
    comptime Table = ColumnTable[DType.float64]
    var x = data[DType.float64](53, 4)
    var y = targets(x, 2)
    # Use the same standardized fixture as the terminal Pipeline estimators.
    var scaler = StandardScaler()
    var scaled = scaler.fit_transform(x)
    var target = Optional(y^)
    var model = PLSSVD(2)
    with assert_raises(contains="requires y"):
        _ = model.fit_transform_output(scaled)
    var dense = model.fit_transform_output(scaled, target)
    assert_true(dense.isa[Dense]())
    same(dense[Dense], model.transform(scaled))
    _ = model.set_output(transform="table")
    var training = model.fit_transform_output(scaled, target)
    assert_true(training.isa[Table]())
    assert_equal(training[Table].schema().names, ["plssvd0", "plssvd1"])
    ref values = training[Table].values()
    same(values, dense[Dense])
    for i in range(values.size):
        print("projection", "PLSSVDConfigured", values.unsafe_get(i))


def forward_labeled_projection() raises:
    var x = data[DType.float64](53, 4)
    var y = targets(x, 0)
    var selected: List[String] = ["plsregression1"]
    var columns = make_column_transformer(ColumnEntry(StandardScaler(), selected^))
    var pipe = make_pipeline(PLS(2).as_table_transformer(), columns^.as_table_transformer())
    var matrix = pipe.fit_transform(x, y.copy())
    assert_equal(matrix.shape[1], 1)
    same(matrix, pipe.transform(x))
    var direct = PLS(2)
    _ = direct.fit(x, y)
    var scores = direct.transform(x)
    var column = zeros[DType.float64](Shape(x.shape[0], 1))
    for i in range(x.shape[0]):
        column.unsafe_set(i, scores[Item(i, 1)])
    var scaler = StandardScaler()
    same(matrix, scaler.fit_transform(column))
    for i in range(matrix.size):
        print("projection", "Forwarded", matrix.unsafe_get(i))


def cross_validation_and_search[dtype: DType](q: Int) raises:
    comptime Regression = PLSRegression[dtype]
    comptime Adapter = DenseSupervisedAdapter[
        Regression, NDArray[dtype], dtype, Int, weight_dtype=DType.float64
    ]
    var x = data[dtype](53, 4)
    var y = targets(x, q)
    var model = Regression(n_components=2)
    var error_policy = ErrorPolicy(True, 0)
    var scores = cross_val_score[Adapter](model, x, y, Adapter(), error_score=error_policy)

    var candidates: List[Int] = [3, 1, 2]
    var grid = Dict[String, List[Int]]()
    grid["n_components"] = candidates.copy()
    var search = GridSearchCV[Adapter](
        model, grid, Adapter(configure_components[dtype]), error_score=error_policy
    )
    _ = search.fit(x, y)
    var results = search.cv_results_()
    assert_equal(scores.size, 5)
    assert_equal(search.n_splits_(), 5)
    assert_equal(len(results.params), len(candidates))
    assert_equal(results.scores.test_scores.shape[2], 1)

    var best_index = 0
    var best_mean = -Float64.MAX
    for candidate in range(len(candidates)):
        var count = candidates[candidate]
        assert_equal(results.params[candidate]["n_components"], count)
        var cursor = KFold(5).split(x.shape[0])
        var total: Float64 = 0
        for fold in range(5):
            var next_split = cursor.next()
            var split = next_split.take()
            var by_hand = Regression(n_components=count)
            _ = by_hand.fit(select_rows(x, split.train), select_rows(y, split.train))
            var expected = by_hand.score(
                select_rows(x, split.test), select_rows(y, split.test)
            )
            var actual = results.scores.test_scores[Item(candidate, fold, 0)]
            assert_equal(actual, expected)
            if count == model.n_components:
                assert_equal(scores[Item(fold)], expected)
            total += expected
            print("fold", q, count, fold, actual)

        var mean = total / 5
        assert_true(abs(results.mean_test_score[Item(candidate, 0)] - mean) < 1e-14)
        if mean > best_mean:
            best_index = candidate
            best_mean = mean

    assert_equal(search.best_index_(), best_index)
    assert_equal(search.best_params_()["n_components"], candidates[best_index])
    assert_true(abs(search.best_score_() - best_mean) < 1e-14)
    assert_false(model.__sklearn_is_fitted__())
    assert_equal(model.n_components, 2)
    assert_false(clone(search).__sklearn_is_fitted__())
    print("winner", q, search.best_index_(), search.best_score_())

    var refit = Regression(n_components=candidates[best_index])
    _ = refit.fit(x, y)
    var prediction = search.predict(x)
    same(prediction, refit.predict(x))
    for i in range(prediction.size):
        print("predict", q, i, prediction.unsafe_get(i))


def main() raises:
    scaled_pls[DType.float64](0)
    scaled_pls[DType.float64](3)
    scaled_pls[DType.float32](0)
    scaled_pls[DType.float32](2)
    canonical_regressors()
    routed_projection_copy[DType.float32]()
    routed_projection_copy[DType.float64]()
    routed_table_projection_copy()
    terminal_only_projection_copy()
    nested_mutable_projection_prefix()
    aliased_pipeline_names()
    labeled_pipeline(PLS(2).as_table_transformer(), "PLSRegression", 0)
    labeled_pipeline(PLSCanonical(2, algorithm="svd").as_table_transformer(), "PLSCanonical", 2)
    labeled_pipeline(CCA(2).as_table_transformer(), "CCA", 2)
    labeled_pipeline(PLSSVD(2).as_table_transformer(), "PLSSVD", 2)
    labeled_step(PLS(2), "PLSRegression", 0)
    labeled_step(PLSCanonical(2, algorithm="svd"), "PLSCanonical", 2)
    labeled_step(CCA(2), "CCA", 2)
    labeled_step(PLSSVD(2), "PLSSVD", 2)
    configured_pipeline(make_pipeline(StandardScaler(), PLS(2)), "PLSRegression", 0)
    configured_pipeline(
        make_pipeline(StandardScaler(), PLSCanonical(2, algorithm="svd")), "PLSCanonical", 2,
    )
    configured_pipeline(make_pipeline(StandardScaler(), CCA(2)), "CCA", 2)
    configured_plssvd()
    forward_labeled_projection()
    unfitted_and_plssvd()
    cloned_pipeline()
    cross_validation_and_search[DType.float64](0)
    cross_validation_and_search[DType.float32](2)
    print("PASS: cross decomposition in Pipeline, clone, cross_val_score and GridSearchCV")
