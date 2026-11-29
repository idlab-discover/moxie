from moxie._feature_metadata import FeatureNamesOut
from moxie.base import ConfigurableTransformOutput, UnsupervisedEstimator
from moxie.metadata_routing import MetadataRequest, TransformCopyRequestProvider
from numojo import NDArray


def selected_output[T: ConfigurableTransformOutput](
    model: T, X: T.Input,
) raises -> T.TransformOutput:
    return model.transform_output(X)


@fieldwise_init
struct CopyProbe[dtype: DType = DType.float32](
    Copyable, FeatureNamesOut, TransformCopyRequestProvider, UnsupervisedEstimator,
):
    """Make forwarded Boolean values observable in the positional remainder."""
    comptime Input = NDArray[Self.dtype]
    comptime Target = Self.Input
    comptime Transformed = Self.Input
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

    def get_transform_request(self) -> Self.Params:
        return self.request.copy()

    def get_feature_names_out(
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        return input_features.copy().or_else(List[String]())

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, y: Optional[Self.Target] = None,
    ) raises -> ref[self] Self:
        return self

    def transform(self, X: Self.Input) raises -> Self.Transformed:
        return X.copy()

    def transform(self, X: Self.Input, copy: Optional[Bool]) raises -> Self.Transformed:
        var output = X.copy()
        output.unsafe_set(1, Scalar[Self.dtype](10.0) if copy.value() else Scalar[Self.dtype](-10.0))
        return output^
