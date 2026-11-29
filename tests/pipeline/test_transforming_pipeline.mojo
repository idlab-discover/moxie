"""Projection, copy routing and feature counts on transformer-only pipelines."""
from moxie.base import (
    ConfigurableTransformOutput, InverseTransformer, LabeledTransformer, UnsupervisedEstimator, clone,
)
from moxie.compose import ColumnEntry, ColumnTable, ColumnTransformer
from moxie.frozen import FrozenEstimator
from moxie.impute import SimpleImputer
from moxie.metadata_routing import (
    InverseTransformCopyRequestProvider, MetadataRequest,
    MutableTransformCopyRequestProvider, MutableTransformOutputCopyRequestProvider,
    MutableTransformTableCopyRequestProvider,
    TransformOutputCopyRequestProvider, TransformTableCopyRequestProvider,
)
from moxie.pipeline import Passthrough, TransformerPipeline, make_pipeline
from moxie.preprocessing import (
    Binarizer, KBinsDiscretizer, KernelCenterer, MinMaxScaler, Normalizer, PolynomialFeatures,
    SplineTransformer, StandardScaler,
)
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_false, assert_raises, assert_true


def inverse[T: InverseTransformer](pipe: T, X: T.Transformed) raises -> T.Input:
    return pipe.inverse_transform(X)


@fieldwise_init
struct CopyProbe[mutable_copy: Bool = False](
    UnsupervisedEstimator, InverseTransformCopyRequestProvider,
    ConfigurableTransformOutput, LabeledTransformer,
    TransformOutputCopyRequestProvider where not mutable_copy,
    TransformTableCopyRequestProvider where not mutable_copy,
    MutableTransformCopyRequestProvider where mutable_copy,
    MutableTransformTableCopyRequestProvider where mutable_copy,
    MutableTransformOutputCopyRequestProvider where mutable_copy,
):
    comptime Input = Int
    comptime Target = Int
    comptime Transformed = Int
    comptime LabeledOutput = Int
    comptime TransformOutput = Int
    comptime Params = MetadataRequest["copy"]

    var request: Self.Params

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.request.copy()

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        self.request = params.copy()
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.request.copy())

    def __sklearn_is_fitted__(self) -> Bool:
        return True

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Int, y: Optional[Int] = None,
    ) raises -> ref[self] Self:
        return self

    def transform(self, X: Int) raises -> Int:
        if X < 0:
            raise Error("negative input")
        return X * 10 + 1

    def get_transform_request(self) -> Self.Params:
        return self.request.copy()

    def transform(self, X: Int, copy: Optional[Bool]) raises -> Int where not Self.mutable_copy:
        return X * 10 + (2 if copy.value() else 3)

    def transform(self, mut X: Int, *, copy: Optional[Bool]) raises -> Int where Self.mutable_copy:
        if copy.value():
            return X * 10 + 2
        X = X * 10 + 3
        return X

    def transform_table(self, X: Int) raises -> Int:
        return self.transform(X) + 1000

    def transform_table(self, X: Int, *, copy: Optional[Bool]) raises -> Int where not Self.mutable_copy:
        return self.transform(X, copy=copy) + 1000

    def transform_table(self, mut X: Int, *, copy: Optional[Bool]) raises -> Int where Self.mutable_copy:
        return self.transform(X, copy=copy) + 1000

    def fit_transform_table(mut self, X: Int, y: Optional[Int] = None) raises -> Int:
        return self.transform_table(X)

    def set_output[origin: MutOrigin](
        ref[origin] self, *, transform: Optional[String] = None,
    ) raises -> ref[self] Self:
        return self

    def transform_output(self, X: Int) raises -> Int:
        return self.transform(X) + 2000

    def transform_output(self, X: Int, *, copy: Optional[Bool]) raises -> Int where not Self.mutable_copy:
        return self.transform(X, copy=copy) + 2000

    def transform_output(self, mut X: Int, *, copy: Optional[Bool]) raises -> Int where Self.mutable_copy:
        return self.transform(X, copy=copy) + 2000

    def fit_transform_output(mut self, X: Int, y: Optional[Int] = None) raises -> Int:
        return self.transform_output(X)

    def get_inverse_transform_request(self) -> Self.Params:
        return self.request.copy()

    def inverse_transform(self, X: Int) raises -> Int:
        return X * 10 + 1

    def inverse_transform(self, X: Int, copy: Optional[Bool]) raises -> Int:
        return X * 10 + (2 if copy.value() else 3)


def check_inverse_copy_arguments() raises:
    var outer = MetadataRequest["copy"]()
    outer.set("outer_copy")
    var inner = MetadataRequest["copy"]()
    inner.set("inner_copy")
    var prefix = FrozenEstimator(CopyProbe(outer^))
    var final = FrozenEstimator(CopyProbe(inner.copy()))
    var left = make_pipeline(prefix^, CopyProbe(inner.copy()))
    var right = make_pipeline(CopyProbe(inner^), FrozenEstimator(final^))
    var pipe = make_pipeline(FrozenEstimator(left^), FrozenEstimator(FrozenEstimator(right^)))
    assert_equal(pipe.inverse_transform(0, metadata={}), 1111)
    assert_equal(pipe.inverse_transform(0, metadata={"outer_copy": False, "inner_copy": True}), 2223)
    assert_equal(pipe.inverse_transform(0, metadata={"inner_copy": False}), 3331)


def check_forward_copy_arguments() raises:
    var outer = MetadataRequest["copy"]()
    outer.set("outer_copy")
    var inner = MetadataRequest["copy"]()
    inner.set("inner_copy")
    var left = make_pipeline(CopyProbe(outer.copy()), CopyProbe(inner.copy()))
    var right = make_pipeline(CopyProbe(inner.copy()), Passthrough[Int]())
    var pipe = make_pipeline(left^, right^)
    assert_equal(pipe.transform(0, metadata={}), 111)
    assert_equal(pipe.transform(0, metadata={"outer_copy": False, "inner_copy": True}), 322)
    assert_equal(pipe.transform(0, metadata={"inner_copy": False}), 133)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform(-1, metadata={"inner_copy": False, "extra": True})

    var terminal = make_pipeline(Passthrough[Int](), CopyProbe(outer.copy()))
    assert_equal(terminal.transform(0, metadata={"outer_copy": False}), 3)

    var mutable_terminal = make_pipeline(Passthrough[Int](), CopyProbe[True](outer.copy()))
    var x = 4
    assert_equal(mutable_terminal.transform(x, metadata={}), 41)
    assert_equal(mutable_terminal.transform(x, metadata={"outer_copy": True}), 42)
    assert_equal(mutable_terminal.transform(x, metadata={"outer_copy": False}), 43)
    assert_equal(x, 4)

    var middle = FrozenEstimator(CopyProbe[True](outer^))
    var tail = make_pipeline(middle^, CopyProbe(inner.copy()))
    with assert_raises(contains="unexpected metadata keys"):
        _ = tail.transform(x, metadata={"outer_copy": False, "inner_copy": True})
    var nested = make_pipeline(Passthrough[Int](), tail^)
    assert_equal(nested.transform(x, metadata={"outer_copy": False, "inner_copy": True}), 432)
    assert_equal(nested.transform(x, metadata={"outer_copy": True}), 421)
    assert_equal(nested.transform(x, metadata={"inner_copy": False}), 413)

    var middle_only = make_pipeline(
        Passthrough[Int](), FrozenEstimator(CopyProbe[True](inner^)), Passthrough[Int](),
    )
    assert_equal(middle_only.transform(x, metadata={"inner_copy": False}), 43)
    assert_equal(x, 4)


def check_labeled_copy_arguments() raises:
    var outer = MetadataRequest["copy"]()
    outer.set("outer_copy")
    var inner = MetadataRequest["copy"]()
    inner.set("inner_copy")
    var tail = make_pipeline(CopyProbe[True](outer^), CopyProbe[True](inner^))
    var pipe = make_pipeline(Passthrough[Int](), tail^)
    var x = 4
    var aliases = {"outer_copy": False, "inner_copy": True}
    assert_equal(pipe.transform_table(x, metadata=aliases), 1432)
    assert_equal(pipe.transform_output(x, metadata=aliases), 2432)
    assert_equal(pipe.transform_table(x, metadata={"inner_copy": False}), 1413)
    assert_equal(pipe.transform_output(x, metadata={}), 2411)
    assert_equal(x, 4)

    ref nested = pipe.estimator
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.transform_table(x, metadata=aliases)
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.transform_output(x, metadata=aliases)
    var table_x = x
    var selected_x = x
    assert_equal(nested.transform_table_inplace(table_x, metadata=aliases), 1432)
    assert_equal(nested.transform_output_inplace(selected_x, metadata=aliases), 2432)
    assert_equal(table_x, 43)
    assert_equal(selected_x, 43)
    var copy_first = {"outer_copy": True}
    assert_equal(nested.transform_table_inplace(x, metadata=copy_first), 1421)
    assert_equal(nested.transform_output_inplace(x, metadata=copy_first), 2421)
    assert_equal(x, 4)

    var invalid = {"outer_copy": False, "extra": True}
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.transform_table_inplace(x, metadata=invalid)
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.transform_output_inplace(x, metadata=invalid)
    assert_equal(x, 4)


def check_borrowed_terminal_copy_arguments() raises:
    var request = MetadataRequest["copy"]()
    request.set("terminal_copy")
    var tail = make_pipeline(Passthrough[Int](), CopyProbe(request^))
    var pipe = make_pipeline(Passthrough[Int](), tail^)
    var x = 4
    assert_equal(pipe.transform_table(x, metadata={"terminal_copy": False}), 1043)
    assert_equal(pipe.transform_output(x, metadata={"terminal_copy": True}), 2042)
    assert_equal(pipe.transform_table_inplace(x, metadata={"terminal_copy": True}), 1042)
    assert_equal(pipe.transform_output_inplace(x, metadata={"terminal_copy": False}), 2043)
    assert_equal(x, 4)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_table(x, metadata={"terminal_copy": False, "extra": True})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_output(x, metadata={"extra": False})


def add_terminal_projection_copy_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var query = X.copy()
    var pipe = make_pipeline(
        MinMaxScaler[dtype](),
        make_pipeline(StandardScaler[dtype](), StandardScaler[dtype]()),
    )
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(query, metadata={"copy": False})
    _ = pipe.fit(X)
    ref prefix = pipe.estimator.transformer
    ref terminal = pipe.estimator.estimator
    _ = prefix.set_transform_request(copy="prefix_copy")
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform_output(query, metadata={"copy": False})
    _ = terminal.set_transform_request(copy="terminal_copy")
    var table = pipe.transform_table(query, metadata={"terminal_copy": False})
    assert_equal(table.schema().names, ["x0", "x1"])
    line.add("terminal_copy_table", table.values())
    var selected = pipe.transform_output(
        query, metadata={"terminal_copy": True, "prefix_copy": False},
    )
    assert_true(selected.isa[Dense]())
    line.add("terminal_copy_selected_dense", selected[Dense])

    _ = pipe.set_output(transform="table")
    _ = prefix.set_transform_request(copy=True)
    _ = terminal.set_transform_request(copy=True)
    var selected_table = pipe.transform_output_inplace(query, metadata={"copy": False})
    assert_true(selected_table.isa[Table]())
    assert_equal(selected_table[Table].schema().names, table.schema().names)
    line.add("terminal_copy_selected_table", selected_table[Table].values())
    line.add("terminal_copy_input_after", query)


def add_forward_copy_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    var prefix = make_pipeline(StandardScaler[dtype](), MinMaxScaler[dtype]())
    var pipe = make_pipeline(prefix^, StandardScaler[dtype]())
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform(X, metadata={"copy": False})

    _ = pipe.fit(X)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform(X, metadata={"copy": False})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform(X, metadata={"copy": False, "extra": True})
    _ = pipe.transformer.transformer.set_transform_request(copy=False)
    _ = pipe.estimator.set_transform_request(copy=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform(X, metadata={"copy": False})

    _ = pipe.transformer.transformer.set_transform_request(copy="first_copy")
    _ = pipe.estimator.set_transform_request(copy="last_copy")
    line.add("forward_aliases", pipe.transform(
        X, metadata={"first_copy": False, "last_copy": True},
    ))
    line.add("forward_terminal_only", pipe.transform(X, metadata={"last_copy": False}))
    _ = pipe.transformer.transformer.set_transform_request(copy=True)
    _ = pipe.estimator.set_transform_request(copy=True)
    line.add("forward_shared", pipe.transform(X, metadata={"copy": False}))
    line.add("forward_input_after", X)


def add_inverse_copy_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    var tail = make_pipeline(MinMaxScaler[dtype](), StandardScaler[dtype]())
    var pipe = make_pipeline(StandardScaler[dtype](), tail^)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.inverse_transform(X, metadata={"copy": False})

    var transformed = pipe.fit_transform(X)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.inverse_transform(transformed, metadata={"copy": False})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.inverse_transform(transformed, metadata={"copy": False, "extra": True})
    _ = pipe.transformer.set_inverse_transform_request(copy=False)
    _ = pipe.estimator.estimator.set_inverse_transform_request(copy=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.inverse_transform(transformed, metadata={"copy": False})

    _ = pipe.transformer.set_inverse_transform_request(copy="outer_copy")
    _ = pipe.estimator.estimator.set_inverse_transform_request(copy="inner_copy")
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.inverse_transform(zeros[dtype](Shape(2, 1)), metadata={"extra": True})
    line.add("inverse_aliases", pipe.inverse_transform(
        transformed, metadata={"outer_copy": False, "inner_copy": True},
    ))
    line.add("inverse_inner_only", pipe.inverse_transform(transformed, metadata={"inner_copy": False}))
    _ = pipe.transformer.set_inverse_transform_request(copy=True)
    _ = pipe.estimator.estimator.set_inverse_transform_request(copy=True)
    line.add("inverse_shared", pipe.inverse_transform(transformed, metadata={"copy": False}))
    line.add("inverse_input_after", transformed)


def add_selected_projection_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var tail = make_pipeline(MinMaxScaler[dtype](), PolynomialFeatures[dtype]())
    var pipe = make_pipeline(StandardScaler[dtype](), tail^)
    comptime assert conforms_to(type_of(pipe), LabeledTransformer)
    comptime assert conforms_to(type_of(pipe), ConfigurableTransformOutput)
    var names: List[String] = ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    var query = zeros[dtype](Shape(2, 2))
    query.unsafe_set(1, Scalar[dtype](5))
    query.unsafe_set(2, Scalar[dtype](7))

    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(query)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_output(query)
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_table(query, metadata={"scale_copy": False})
    with assert_raises(contains="NotFittedError"):
        _ = pipe.transform_output(query, metadata={"scale_copy": False})
    with assert_raises(contains="StandardScaler output must be"):
        _ = pipe.set_output(transform="invalid")

    var dense = pipe.fit_transform_output(X)
    assert_true(dense.isa[Dense]())
    line.add("selected_default_training", dense[Dense])
    var labeled = pipe.fit_transform_table(X)
    assert_equal(labeled.schema().names, names)
    line.add("labeled_training", labeled.values())
    var projected = pipe.transform_table(query)
    assert_equal(projected.schema().names, names)
    line.add("labeled_query", projected.values())

    _ = pipe.set_output(transform="table")
    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.transform_output(query)
    var training = fresh.fit_transform_output(X, Optional(X.copy()))
    assert_true(training.isa[Table]())
    assert_equal(training[Table].schema().names, names)
    line.add("selected_table_training", training[Table].values())
    var selected = pipe.transform_output(query)
    assert_true(selected.isa[Table]())
    assert_true(pipe.transformer.transform_output(query).isa[Table]())
    assert_equal(selected[Table].schema().names, names)
    line.add("selected_table_query", selected[Table].values())
    line.add("ordinary_transform", pipe.transform(query))

    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform_table(query, metadata={"copy": False})
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform_output(query, metadata={"copy": False})
    _ = pipe.transformer.set_transform_request(copy="scale_copy")
    var metadata = {"scale_copy": False}
    var routed_table = pipe.transform_table(query, metadata=metadata)
    var routed_output = pipe.transform_output(query, metadata=metadata)
    assert_equal(routed_table.schema().names, names)
    assert_equal(routed_output[Table].schema().names, names)
    line.add("routed_table_query", routed_table.values())
    line.add("routed_selected_query", routed_output[Table].values())
    line.add("routed_input_after", query)

    var reset = pipe.set_output(transform="default").transform_output(query)
    assert_true(reset.isa[Dense]())
    line.add("selected_default_query", reset[Dense])
    var refitted = fresh.fit_transform_output(query)
    assert_true(refitted.isa[Table]())
    line.add("selected_refit_training", refitted[Table].values())


def check_training_projection_copy_arguments() raises:
    var outer = MetadataRequest["copy"]()
    outer.set("outer_copy")
    var inner = MetadataRequest["copy"]()
    inner.set("inner_copy")
    var pipe = make_pipeline(
        CopyProbe(outer^),
        make_pipeline(CopyProbe(inner^), CopyProbe(MetadataRequest["copy"]())),
    )
    var x = 4
    with assert_raises(contains="negative input"):
        _ = pipe.fit_transform_table(-1, metadata=Dict[String, Bool]())
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(-1, metadata={"copy": False})
    assert_equal(pipe.fit_transform_table(x, metadata={"outer_copy": False, "inner_copy": True}), 5321)
    assert_equal(pipe.fit_transform_output(x, metadata={"outer_copy": True, "inner_copy": False}), 6231)
    assert_equal(x, 4)

    var unset = make_pipeline(CopyProbe(MetadataRequest["copy"]()), CopyProbe(MetadataRequest["copy"]()))
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = unset.fit_transform_output(-1, metadata={"copy": False})


def add_training_projection_copy_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var first = StandardScaler[dtype]()
    var inner = StandardScaler[dtype](with_mean=False)
    var last = PolynomialFeatures[dtype]()
    _ = first.set_transform_request(copy="first_copy").fit(X)
    _ = inner.set_transform_request(copy="inner_copy").fit(X)
    var pipe = make_pipeline(
        FrozenEstimator(first^),
        make_pipeline(FrozenEstimator(inner^), last^),
    )

    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(X, metadata={"first_copy": False, "extra": True})
    assert_false(pipe.__sklearn_is_fitted__())

    var metadata = {"first_copy": False, "inner_copy": True}
    var labeled = pipe.fit_transform_table(X, metadata=metadata)
    var names: List[String] = ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    assert_equal(labeled.schema().names, names)
    line.add("training_copy_labeled", labeled.values())
    var selected = pipe.fit_transform_output(X, Optional(X.copy()), metadata=metadata)
    assert_true(selected.isa[Dense]())
    line.add("training_copy_dense", selected[Dense])

    _ = pipe.set_output(transform="table")
    var fresh = clone(pipe)
    var refitted = fresh.fit_transform_output(X, metadata={"first_copy": True, "inner_copy": False})
    assert_true(refitted.isa[Table]())
    assert_equal(refitted[Table].schema().names, names)
    line.add("training_copy_selected", refitted[Table].values())
    line.add("training_copy_empty", fresh.fit_transform_table(X, metadata=Dict[String, Bool]()).values())
    line.add("training_copy_input_after", X)


def add_weighted_projection_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var first = StandardScaler[dtype]()
    var last = StandardScaler[dtype]()
    var first_weights = zeros[dtype](Shape(3))
    var last_weights = zeros[dtype](Shape(3))
    for i in range(3):
        first_weights.unsafe_set(i, Scalar[dtype](i + 1))
        last_weights.unsafe_set(i, Scalar[dtype](3 - i))
    var pipe = make_pipeline(
        make_pipeline(first^, Passthrough[Dense]()),
        make_pipeline(Passthrough[Dense](), last^),
    )
    var standard = {"sample_weight": first_weights.copy()}
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform_table(X, metadata=standard)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit_transform(X, metadata=standard)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.fit(X, metadata=standard)
    assert_false(pipe.transformer.transformer.__sklearn_is_fitted__())
    assert_false(pipe.__sklearn_is_fitted__())
    _ = pipe.transformer.transformer.set_fit_request(sample_weight="first_weight")
    _ = pipe.estimator.estimator.set_fit_request(sample_weight="last_weight")
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit_transform_output(X, metadata={"extra": first_weights.copy()})
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.fit_transform(X, metadata={
            "first_weight": first_weights.copy(), "extra": first_weights.copy(),
        })
    with assert_raises(contains="Pipeline.fit got unexpected metadata keys"):
        _ = pipe.fit(X, metadata={
            "first_weight": first_weights.copy(), "extra": first_weights.copy(),
        })
    assert_false(pipe.transformer.transformer.__sklearn_is_fitted__())
    assert_false(pipe.estimator.estimator.__sklearn_is_fitted__())

    var weights = {"first_weight": first_weights.copy(), "last_weight": last_weights.copy()}
    var fitted = clone(pipe)
    assert_false(fitted.__sklearn_is_fitted__())
    line.add("weighted_fit", fitted.fit(X, Optional(X.copy()), metadata=weights).transform(X))
    var training: Dense = pipe.fit_transform(X, metadata=weights)
    line.add("weighted_fit_transform", training)
    var table = pipe.fit_transform_table(X, metadata=weights)
    assert_equal(table.schema().names[0], "x0")
    assert_equal(table.schema().names[1], "x1")
    line.add("weighted_training_table", table.values())
    var dense = pipe.fit_transform_output(X, metadata=weights)
    assert_true(dense.isa[Dense]())
    line.add("weighted_training_dense", dense[Dense])

    _ = pipe.set_output(transform="table")
    var fresh = clone(pipe)
    assert_false(fresh.__sklearn_is_fitted__())
    var selected = fresh.fit_transform_output(X, Optional(X.copy()), metadata=weights)
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].schema().names, table.schema().names)
    line.add("weighted_training_selected", selected[Table].values())
    var last_only = {"last_weight": last_weights.copy()}
    line.add("weighted_fit_refit", fitted.fit(X, metadata=last_only).transform(X))
    line.add("weighted_fit_transform_refit", fresh.fit_transform(X, metadata=last_only))
    line.add("weighted_training_refit", fresh.fit_transform_table(X, metadata=last_only).values())
    var empty = Dict[String, Dense]()
    line.add("weighted_fit_empty", fitted.fit(X, metadata=empty).transform(X))
    line.add("weighted_fit_transform_empty", fresh.fit_transform(X, metadata=empty))
    line.add("weighted_training_empty", fresh.fit_transform_table(X, metadata=empty).values())

    var scale = StandardScaler[dtype]()
    _ = scale.set_fit_request(sample_weight=True)
    var polynomial = make_pipeline(scale^, PolynomialFeatures[dtype]())
    _ = polynomial.set_output(transform="table")
    var selected_polynomial = polynomial.fit_transform_output(X, metadata=standard)
    line.add("weighted_prefix_only", selected_polynomial[Table].values())


def add_joint_projection_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var scale = StandardScaler[dtype]()
    _ = scale.set_fit_request(sample_weight="scale_weight")
    var fixed = StandardScaler[dtype](with_mean=False)
    _ = fixed.fit(X).set_transform_request(copy="inner_copy")
    var frozen = FrozenEstimator(fixed^)
    var pipe = make_pipeline(
        clone(scale), make_pipeline(clone(frozen), PolynomialFeatures[dtype]()),
    )
    var weights = zeros[dtype](Shape(3))
    var last_weights = zeros[dtype](Shape(3))
    for i in range(3):
        weights.unsafe_set(i, Scalar[dtype](i + 1))
        last_weights.unsafe_set(i, Scalar[dtype](3 - i))
    var metadata = {"scale_weight": weights.copy()}
    var invalid = {"extra": weights.copy()}
    var flags = {"inner_copy": False}
    with assert_raises(contains="Pipeline.fit_transform_table got unexpected metadata keys"):
        _ = pipe.fit_transform_table(X, metadata=metadata, copy_metadata={"extra": False})
    with assert_raises(contains="Pipeline.fit_transform_output got unexpected metadata keys"):
        _ = pipe.fit_transform_output(X, metadata=invalid, copy_metadata=flags)
    assert_false(pipe.transformer.__sklearn_is_fitted__())
    var table = pipe.fit_transform_table(X, metadata=metadata, copy_metadata=flags)
    assert_equal(table.schema().names, ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"])
    line.add("joint_training_table", table.values())
    var dense = pipe.fit_transform_output(X, metadata=metadata, copy_metadata=flags)
    assert_true(dense.isa[Dense]())
    line.add("joint_training_dense", dense[Dense])
    _ = pipe.set_output(transform="table")
    var selected = pipe.fit_transform_output(X, Optional(X.copy()), metadata=metadata, copy_metadata=flags)
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].schema().names, table.schema().names)
    line.add("joint_training_selected", selected[Table].values())
    var weights_only = pipe.fit_transform_table(X, metadata=metadata, copy_metadata=Dict[String, Bool]())
    line.add("joint_training_weights_only", weights_only.values())
    var copy_only = pipe.fit_transform_output(X, metadata=Dict[String, Dense](), copy_metadata=flags)
    line.add("joint_training_copy_only", copy_only[Table].values())

    var last = StandardScaler[dtype]()
    _ = last.set_fit_request(sample_weight="last_weight")
    var nested = make_pipeline(scale^, make_pipeline(frozen^, last^))
    var terminal_weights = {"scale_weight": weights^, "last_weight": last_weights^}
    line.add("joint_training_weighted_terminal", nested.fit_transform_table(
        X, metadata=terminal_weights, copy_metadata=flags,
    ).values())
    line.add("joint_training_input_after", X)


def add_spline_weight_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var weights = zeros[dtype](Shape(3))
    weights.unsafe_set(1, 1)
    weights.unsafe_set(2, 1)
    var spline = SplineTransformer[dtype](n_knots=3, degree=1)
    var prefix = make_pipeline(spline.copy(), Passthrough[Dense]())
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = prefix.fit_transform(X, metadata={"sample_weight": weights.copy()})
    assert_false(prefix.transformer.__sklearn_is_fitted__())
    _ = prefix.transformer.set_fit_request(sample_weight="knot_weight").set_fit_request()
    var routed = clone(prefix)
    _ = prefix.transformer.set_fit_request(sample_weight=False)
    assert_false(prefix.transformer.get_metadata_routing().requested_name())
    var metadata = {"knot_weight": weights.copy()}
    line.add("spline_weighted_prefix", routed.fit_transform(X, metadata=metadata))
    assert_equal(routed.transformer.bsplines_[0].t.unsafe_get(1), 4)
    line.add("spline_unweighted_refit", routed.fit_transform(X))
    assert_equal(routed.transformer.bsplines_[0].t.unsafe_get(1), 2)
    line.add("spline_weighted_refit", routed.fit(X, metadata=metadata).transform(X))

    _ = spline.set_fit_request(sample_weight=True)
    var terminal = make_pipeline(Passthrough[Dense](), spline.copy())
    _ = terminal.set_output(transform="table")
    var selected = terminal.fit_transform_output(X, metadata={"sample_weight": weights.copy()})
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].schema().names[3], "x1_sp_0")
    line.add("spline_weighted_terminal", selected[Table].values())

    var columns = ColumnTransformer(
        ColumnEntry[SplineTransformer[dtype], dtype]("spline", spline^, [0])
    )
    var table = columns.fit_transform_table(X, metadata={"sample_weight": weights.copy()})
    assert_equal(table.schema().names[0], "spline__x0_sp_0")
    line.add("spline_weighted_columns", table.values())


def add_discretizer_weight_cases[dtype: DType](
    X: NDArray[dtype], mut line: ResultLine,
) raises:
    comptime Dense = NDArray[dtype]
    comptime Table = ColumnTable[dtype]
    var weights = zeros[dtype](Shape(3))
    weights.unsafe_set(1, 1)
    weights.unsafe_set(2, 1)
    var bins = KBinsDiscretizer[dtype](3, encode="ordinal", strategy="uniform")
    var prefix = make_pipeline(bins.copy(), Passthrough[Dense]())
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = prefix.fit_transform(X, metadata={"sample_weight": weights.copy()})
    assert_false(prefix.transformer.__sklearn_is_fitted__())
    _ = prefix.transformer.set_fit_request(sample_weight="bin_weight")
    var routed = clone(prefix)
    var metadata = {"bin_weight": weights.copy()}
    line.add("bins_weighted_prefix", routed.fit_transform(X, metadata=metadata))
    assert_equal(routed.transformer.bin_edges_[0].unsafe_get(0), 4)
    line.add("bins_unweighted_refit", routed.fit_transform(X))
    assert_equal(routed.transformer.bin_edges_[0].unsafe_get(0), 2)
    line.add("bins_weighted_refit", routed.fit(X, metadata=metadata).transform(X))

    _ = bins.set_fit_request(sample_weight=True)
    var terminal = make_pipeline(Passthrough[Dense](), bins.copy())
    _ = terminal.set_output(transform="table")
    var selected = terminal.fit_transform_output(X, metadata={"sample_weight": weights.copy()})
    assert_equal(selected[Table].schema().names, ["x0", "x1"])
    line.add("bins_weighted_terminal", selected[Table].values())

    _ = bins.set_fit_request(sample_weight="bin_weight")
    var columns = ColumnTransformer(
        ColumnEntry[KBinsDiscretizer[dtype], dtype]("bins", bins^, [0])
    )
    var table = columns.fit_transform_table(X, metadata=metadata)
    assert_equal(table.schema().names, ["bins__x0"])
    line.add("bins_weighted_columns", table.values())


def add_simple_copy_cases[dtype: DType](mut line: ResultLine) raises:
    comptime Table = ColumnTable[dtype]
    var X = zeros[dtype](Shape(2, 2))
    X.unsafe_set(1, 2)
    X.unsafe_set(2, 3)
    var pipe = make_pipeline(
        Normalizer[dtype](),
        make_pipeline(Binarizer[dtype](threshold=0.5), KernelCenterer[dtype]()),
    )
    _ = pipe.transformer.set_transform_request(copy="norm_copy")
    _ = pipe.estimator.transformer.set_transform_request(copy="binary_copy")
    _ = pipe.fit(X)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = pipe.transform(X, metadata={"copy": False})
    _ = pipe.estimator.estimator.set_transform_request(copy="kernel_copy")
    var metadata: Dict[String, Bool] = {
        "norm_copy": False, "binary_copy": True, "kernel_copy": False,
    }
    line.add("simple_copy_dense", pipe.transform(X, metadata=metadata))
    var labeled = pipe.transform_table(X, metadata=metadata)
    assert_equal(labeled.schema().names, ["kernelcenterer0", "kernelcenterer1"])
    line.add("simple_copy_labeled", labeled.values())
    _ = pipe.set_output(transform="table")
    var selected = pipe.transform_output(X, metadata=metadata)
    assert_true(selected.isa[Table]())
    assert_equal(selected[Table].schema().names, labeled.schema().names)
    line.add("simple_copy_selected", selected[Table].values())
    line.add("simple_copy_input_after", X)
    with assert_raises(contains="unexpected metadata keys"):
        _ = pipe.transform_output(X, metadata={"extra": False})


def check_scalers[dtype: DType]() raises:
    var X = zeros[dtype](Shape(3, 2))
    var values: List[Int] = [2, 3, 4, 9, 6, 3]
    for i in range(X.size):
        X.unsafe_set(i, Scalar[dtype](values[i]))
    var pipe = make_pipeline(StandardScaler[dtype](), MinMaxScaler[dtype]())
    with assert_raises(contains="NotFittedError"):
        _ = pipe.inverse_transform(X)
    with assert_raises(contains="AttributeError: StandardScaler has no n_features_in_ before fit"):
        _ = pipe.n_features_in_()

    var line = ResultLine(String(dtype))
    _ = pipe.transformer.fit(X)
    assert_false(pipe.__sklearn_is_fitted__())
    line.integer("prefix_only_width", pipe.n_features_in_())
    var transformed = pipe.fit_transform(X)
    line.integer("fitted_width", pipe.get_n_features_in())
    var restored: NDArray[dtype] = inverse(pipe, transformed)
    line.add("restored", restored)
    line.add("new_values", inverse(pipe, zeros[dtype](Shape(2, 2))))
    with assert_raises():
        _ = pipe.inverse_transform(zeros[dtype](Shape(2, 1)))

    var fresh = clone(pipe)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.inverse_transform(transformed)
    with assert_raises(contains="AttributeError: StandardScaler has no n_features_in_ before fit"):
        _ = fresh.n_features_in_()
    var params = fresh.get_params()
    params.estimator.feature_range = (-1.0, 1.0)
    _ = fresh.set_params(params).fit(X)
    line.add("refit", fresh.inverse_transform(transformed))
    line.add("original", pipe.inverse_transform(transformed))
    _ = fresh.fit(zeros[dtype](Shape(3, 4)))
    line.integer("refit_width", fresh.n_features_in_())
    line.integer("original_width", pipe.n_features_in_())
    add_forward_copy_cases(X, line)
    add_inverse_copy_cases(X, line)
    add_selected_projection_cases(X, line)
    add_terminal_projection_copy_cases(X, line)
    add_simple_copy_cases[dtype](line)
    add_training_projection_copy_cases(X, line)
    add_weighted_projection_cases(X, line)
    add_joint_projection_cases(X, line)
    add_spline_weight_cases(X, line)
    add_discretizer_weight_cases(X, line)
    line.emit()


def main() raises:
    comptime assert not conforms_to(
        TransformerPipeline[StandardScaler[], Passthrough[NDArray[DType.float64]]], LabeledTransformer
    )
    comptime assert not conforms_to(
        TransformerPipeline[StandardScaler[], Passthrough[NDArray[DType.float64]]], ConfigurableTransformOutput
    )
    comptime assert not conforms_to(
        TransformerPipeline[SimpleImputer[], StandardScaler[]], InverseTransformer
    )
    comptime assert not conforms_to(
        TransformerPipeline[StandardScaler[], SimpleImputer[]], InverseTransformer
    )
    check_inverse_copy_arguments()
    check_forward_copy_arguments()
    check_labeled_copy_arguments()
    check_borrowed_terminal_copy_arguments()
    check_training_projection_copy_arguments()
    check_scalers[DType.float32]()
    check_scalers[DType.float64]()
