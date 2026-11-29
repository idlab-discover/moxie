"""Inverse transforms and input feature counts on transformer-only pipelines."""
from moxie.base import InverseTransformer, UnsupervisedEstimator, clone
from moxie.frozen import FrozenEstimator
from moxie.impute import SimpleImputer
from moxie.metadata_routing import InverseTransformCopyRequestProvider, MetadataRequest
from moxie.pipeline import TransformerPipeline, make_pipeline
from moxie.preprocessing import MinMaxScaler, StandardScaler
from numojo import NDArray, Shape, zeros
from parity_io import ResultLine
from std.testing import assert_equal, assert_false, assert_raises


def inverse[T: InverseTransformer](pipe: T, X: T.Transformed) raises -> T.Input:
    return pipe.inverse_transform(X)


@fieldwise_init
struct InverseCopyProbe(UnsupervisedEstimator, InverseTransformCopyRequestProvider):
    comptime Input = Int
    comptime Target = Int
    comptime Transformed = Int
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
        return X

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
    var prefix = FrozenEstimator(InverseCopyProbe(outer^))
    var final = FrozenEstimator(InverseCopyProbe(inner.copy()))
    var left = make_pipeline(prefix^, InverseCopyProbe(inner.copy()))
    var right = make_pipeline(InverseCopyProbe(inner^), FrozenEstimator(final^))
    var pipe = make_pipeline(left^, right^)
    assert_equal(pipe.inverse_transform(0, metadata={}), 1111)
    assert_equal(pipe.inverse_transform(0, metadata={"outer_copy": False, "inner_copy": True}), 2223)
    assert_equal(pipe.inverse_transform(0, metadata={"inner_copy": False}), 3331)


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
    add_inverse_copy_cases(X, line)
    line.emit()


def main() raises:
    comptime assert not conforms_to(
        TransformerPipeline[SimpleImputer[], StandardScaler[]], InverseTransformer
    )
    comptime assert not conforms_to(
        TransformerPipeline[StandardScaler[], SimpleImputer[]], InverseTransformer
    )
    check_inverse_copy_arguments()
    check_scalers[DType.float32]()
    check_scalers[DType.float64]()
