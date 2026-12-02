"""Dense feature-map validation and ownership; no approximation engines."""
from numojo import NDArray
from std.math import isfinite
from moxie.utils.validation import FittedState, check_array_shape, estimator_name


def validate_matrix[dtype: DType](x: NDArray[dtype], nonnegative: Bool = False) raises:
    comptime assert dtype == DType.float32 or dtype == DType.float64
    if x.ndim != 2:
        raise Error("ValueError: expected a dense rank-2 matrix")
    if x.shape[0] <= 0 or x.shape[1] <= 0:
        raise Error("ValueError: expected nonempty samples and features")
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            var value = x.unsafe_get(i * Int(x.strides[0]) + j * Int(x.strides[1]))
            if not isfinite(value):
                raise Error("ValueError: input must be finite")
            if nonnegative and value < 0:
                raise Error("ValueError: input must be nonnegative")


def validate_input[dtype: DType, //, E: AnyType](x: NDArray[dtype], nonnegative: Bool = False) raises:
    """`validate_matrix` with `check_array`'s minimum-size message for estimator `E`."""
    if x.ndim == 2:
        check_array_shape[E](x.shape[0], x.shape[1])
    validate_matrix(x, nonnegative)


def owned_snapshot[dtype: DType](x: NDArray[dtype]) raises -> NDArray[dtype]:
    validate_matrix(x)
    return x.copy()


def component_width(n_components: Int) raises -> Int:
    if n_components < 1:
        raise Error("ValueError: n_components must be positive")
    return n_components


def additive_width(n_features: Int, sample_steps: Int) raises -> Int:
    if n_features < 1 or sample_steps < 1:
        raise Error("ValueError: features and sample_steps must be positive")
    # Guard native signed integer arithmetic before multiplication.
    var limit = Int.MAX
    if sample_steps > limit // 2 + 1:
        raise Error("ValueError: feature count overflow")
    var blocks = 2 * (sample_steps - 1) + 1
    if n_features > limit // blocks:
        raise Error("ValueError: feature count overflow")
    return n_features * blocks


def basis_width(n_samples: Int, n_components: Int) raises -> Int:
    var requested = component_width(n_components)
    if n_samples < 1:
        raise Error("ValueError: training samples must be positive")
    return min(n_samples, requested)


def check_transform_input[E: AnyType, dtype: DType](fitted: FittedState, x: NDArray[dtype]) raises:
    """`check_is_fitted` then `validate_data(reset=False)` for a fitted feature map."""
    fitted.check_fitted[E]()
    validate_input[E](x)
    fitted.check_n_features[E](x.shape[1])


def prefixed_feature_names[E: AnyType](
    fitted: FittedState, n_features_out: Int, input_features: Optional[List[String]],
) raises -> List[String]:
    """`ClassNamePrefixFeaturesOutMixin.get_feature_names_out`: lowercase class name plus index."""
    _ = fitted.feature_names_in[E](input_features, generate_names=False)
    var prefix = estimator_name[E]().lower()
    var names = List[String](capacity=n_features_out)
    for k in range(n_features_out):
        names.append(prefix + String(k))
    return names^
