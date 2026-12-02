# Adapted from scikit-learn; SPDX-License-Identifier: BSD-3-Clause
"""Public native selector mixin backed by the family's single mapping engine."""
import numojo as nm
from moxie.utils.validation import check_2d, FeatureNamesOut, check_array_shape, check_feature_names
from moxie.compose._table import ColumnTable
from std.math import isfinite
from ._selection import SelectionState, SupportResult, optional_names

trait SelectorMixin(FeatureNamesOut):
    """Implement dtype and _selection_state; opt into NaNs with _allows_nan.

    Fitting and estimator configuration belong to the implementing estimator.
    The returned state is an owned snapshot, including fitted feature names.
    """
    comptime dtype: DType

    def _selection_state(self) raises -> SelectionState:
        ...

    def _allows_nan(self) -> Bool:
        return False

    def get_support(self, indices: Bool = False) raises -> SupportResult:
        return self._selection_state().get_support[Self](indices)

    def transform(self, X: nm.NDArray[Self.dtype]) raises -> nm.NDArray[Self.dtype]:
        validate_selector_input[Self](X, self._allows_nan())
        return self._selection_state().transform[Self](X)

    def _transform_selector_table(
        self, X: nm.NDArray[Self.dtype],
    ) raises -> ColumnTable[Self.dtype]:
        validate_selector_input[Self](X, self._allows_nan())
        var selected = self._selection_state()
        return ColumnTable[Self.dtype](
            selected.transform[Self](X), selected.get_feature_names_out[Self](),
        )

    def inverse_transform(self, X: nm.NDArray[Self.dtype]) raises -> nm.NDArray[Self.dtype]:
        var selected = self._selection_state()
        validate_selector_input[Self](X)
        return selected.inverse_transform[Self](X)

    def get_feature_names_out(self, input_features: List[String]) raises -> List[String]:
        return self._selection_state().get_feature_names_out[Self](input_features)

    def get_feature_names_out(self, input_features: Optional[List[String]] = None) raises -> List[String]:
        return self._selection_state().get_feature_names_out[Self](input_features)


def validate_selector_input[dtype: DType, //, E: AnyType](X: nm.NDArray[dtype], allow_nan: Bool = False) raises:
    """Rank, `check_array` minimums and finiteness on behalf of selector `E`."""
    comptime assert dtype == DType.float32 or dtype == DType.float64
    check_2d[E](X.ndim)
    check_array_shape[E](X.shape[0], X.shape[1])
    # sklearn's allow_nan tag disables all finite checks for transform.
    if not allow_nan:
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if not isfinite(X.unsafe_get(i * Int(X.strides[0]) + j * Int(X.strides[1]))):
                    raise Error("ValueError: X contains NaN or infinity")


def _selector_table_mode(transform: Optional[String], current: Bool) raises -> Bool:
    if not transform:
        return current
    ref mode = transform.value()
    if mode != "default" and mode != "table":
        raise Error("ValueError: selector output must be 'default' or 'table'")
    return mode == "table"


def _check_selector_table_names[dtype: DType](
    X: ColumnTable[dtype], fitted_names: List[String],
) raises:
    check_feature_names(optional_names(X.schema().names), optional_names(fitted_names))
