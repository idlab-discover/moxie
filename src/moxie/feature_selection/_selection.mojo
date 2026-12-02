"""Dense selector plumbing. Behavioral reference: sklearn _base.py (BSD-3-Clause)."""
import numojo as nm
from std.utils import Variant
from moxie.utils.validation import check_2d, FittedState, check_array_shape

comptime SupportResult = Variant[List[Bool], List[Int]]


def optional_names(names: List[String]) -> Optional[List[String]]:
    """Moxie's empty name list means "no feature names" (sklearn None)."""
    if len(names) == 0:
        return None
    return names.copy()


struct SelectionState(Copyable, Movable, Defaultable):
    """Owned support mask plus fitted input metadata.

    Algorithms commit a mask only after successful fitting. Every check takes
    the public estimator type `E` that raises, for scikit-learn's messages.
    """
    var _mask: List[Bool]
    var fitted: FittedState

    def reset(mut self):
        self._mask = List[Bool]()
        self.fitted.reset()

    def commit(mut self, mask: List[Bool], names: List[String] = List[String]()) raises:
        if len(mask) == 0:
            raise Error("ValueError: fitting requires at least one feature")
        self.fitted.record_fit(len(mask), optional_names(names))
        self._mask = mask.copy()

    def is_fitted(self) -> Bool:
        return self.fitted.is_fitted()

    def check[E: AnyType](self) raises:
        self.fitted.check_fitted[E]()

    def n_features[E: AnyType](self) raises -> Int:
        self.check[E]()
        return len(self._mask)

    def names(self) -> List[String]:
        """Fitted feature names, or an empty list when fit saw none."""
        if self.fitted.feature_names_in_:
            return self.fitted.feature_names_in_.value().copy()
        return List[String]()

    def feature_names_in[E: AnyType](self) raises -> List[String]:
        self.check[E]()
        return self.names()

    def get_support[E: AnyType](self, indices: Bool = False) raises -> SupportResult:
        self.check[E]()
        if indices:
            var result = List[Int]()
            for j in range(len(self._mask)):
                if self._mask[j]:
                    result.append(j)
            return SupportResult(result^)
        return SupportResult(self._mask.copy())

    def selected_count[E: AnyType](self) raises -> Int:
        self.check[E]()
        var count = 0
        for j in range(len(self._mask)):
            count += Int(self._mask[j])
        return count

    def get_feature_names_out[E: AnyType](
        self, input_features: Optional[List[String]] = None,
    ) raises -> List[String]:
        var names = self.fitted.feature_names_in[E](input_features)
        var result = List[String]()
        for j in range(len(self._mask)):
            if self._mask[j]:
                result.append(names[j])
        return result^

    def get_feature_names_out[E: AnyType](self, input_features: List[String]) raises -> List[String]:
        """An empty list selects fitted or generated names, as None does."""
        return self.get_feature_names_out[E](optional_names(input_features))

    def transform[dtype: DType, //, E: AnyType](self, x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        comptime assert dtype == DType.float32 or dtype == DType.float64
        self.check[E]()
        check_2d[E](x.ndim)
        check_array_shape[E](x.shape[0], x.shape[1])
        self.fitted.check_n_features[E](x.shape[1])
        var count = self.selected_count[E]()
        var result = nm.zeros[dtype](nm.Shape(x.shape[0], count))
        for i in range(x.shape[0]):
            var k = 0
            for j in range(len(self._mask)):
                if self._mask[j]:
                    result.unsafe_set(i * count + k, x.unsafe_get(i * Int(x.strides[0]) + j * Int(x.strides[1])))
                    k += 1
        return result^

    def inverse_transform[dtype: DType, //, E: AnyType](self, x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        comptime assert dtype == DType.float32 or dtype == DType.float64
        self.check[E]()
        check_2d[E](x.ndim)
        check_array_shape[E](x.shape[0], x.shape[1])
        if x.shape[1] != self.selected_count[E]():
            raise Error("ValueError: X has a different shape than during fitting.")
        var width = len(self._mask)
        var result = nm.zeros[dtype](nm.Shape(x.shape[0], width))
        for i in range(x.shape[0]):
            var k = 0
            for j in range(width):
                if self._mask[j]:
                    result.unsafe_set(i * width + j, x.unsafe_get(i * Int(x.strides[0]) + k * Int(x.strides[1])))
                    k += 1
        return result^
