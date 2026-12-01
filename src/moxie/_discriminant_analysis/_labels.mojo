# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Categorical class-label bookkeeping shared by LDA and QDA.

Mirrors `sklearn.utils.multiclass.unique_labels` / `np.unique` ordering and
`sklearn.utils._encode._encode`: classes are sorted ascending and each sample is
encoded as the index of its label in `classes_`.
"""

from std.math import floor, isfinite
from numojo import Item, NDArray

comptime ClassLabel = Copyable & Comparable & Writable & Deinitable
"""Requirements on a class-label type: ordered, printable and copyable.

`Int` and `String` both satisfy it, so estimators accept integer or text labels.
"""


comptime _floating_array_labels[dtype: DType] = (
    dtype == DType.float32 or dtype == DType.float64
)

comptime supports_numeric_array_labels[L: ClassLabel, dtype: DType] = (
    (dtype.is_integral() or dtype == DType.bool or _floating_array_labels[dtype])
    and (
        L == Scalar[dtype]
        or (L == Bool and dtype == DType.bool)
        or (L == Int and dtype != DType.uint64)
    )
)


def _validate_float_label(value: Float64) raises:
    if not isfinite(value):
        raise Error("ValueError: Input y contains NaN or infinity")
    # The reference classifies floats through an int64 round trip.
    if (
        value < -9223372036854775808.0
        or value >= 9223372036854775808.0
        or floor(value) != value
    ):
        raise Error("ValueError: continuous y is not a classification target")


def validate_list_labels[L: ClassLabel](y: List[L]) raises:
    """Apply the floating target contract to native scalar Lists as well."""
    comptime if L == Float32:
        for label in y:
            _validate_float_label(Float64(rebind[Float32](label)))
    elif L == Float64:
        for label in y:
            _validate_float_label(rebind[Float64](label))


def numeric_array_labels[L: ClassLabel, dtype: DType](
    y: NDArray[dtype],
) raises -> List[L] where supports_numeric_array_labels[L, dtype]:
    """Read a vector or single column in logical row order."""
    if y.ndim != 1 and (y.ndim != 2 or y.shape[1] != 1):
        raise Error("ValueError: y must be a one-dimensional array or a single column")
    var labels = List[L](capacity=y.shape[0])
    for row in range(y.shape[0]):
        var label = y[Item(row)] if y.ndim == 1 else y[Item(row, 0)]
        comptime if _floating_array_labels[dtype]:
            _validate_float_label(Float64(label))
        comptime if L == Bool and dtype == DType.bool:
            labels.append(rebind_var[L](Bool(label)))
        elif L == Int:
            labels.append(rebind_var[L](Int(label)))
        else:
            labels.append(rebind_var[L](label))
    return labels^


def sorted_unique[L: ClassLabel](y: List[L]) -> List[L]:
    """Return the distinct labels of `y` in ascending order (like `np.unique`)."""
    var classes = List[L]()
    for i in range(len(y)):
        # Binary search for the insertion point in the sorted prefix.
        var lo = 0
        var hi = len(classes)
        while lo < hi:
            var mid = (lo + hi) // 2
            if classes[mid] < y[i]:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(classes) and classes[lo] == y[i]:
            continue
        classes.insert(lo, y[i].copy())
    return classes^


def label_index[L: ClassLabel](classes: List[L], label: L) -> Int:
    """Index of `label` in sorted `classes`, or -1 when absent."""
    var lo = 0
    var hi = len(classes)
    while lo < hi:
        var mid = (lo + hi) // 2
        if classes[mid] < label:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(classes) and classes[lo] == label:
        return lo
    return -1


def encode_labels[L: ClassLabel](y: List[L], classes: List[L]) raises -> List[Int]:
    """Encode each label as its index in `classes`; unknown labels raise."""
    var codes = List[Int](capacity=len(y))
    for i in range(len(y)):
        var code = label_index(classes, y[i])
        if code < 0:
            raise Error(String("ValueError: y contains previously unseen label ", y[i]))
        codes.append(code)
    return codes^


def class_counts(codes: List[Int], n_classes: Int) -> List[Int]:
    """Number of samples per encoded class (like `np.bincount(minlength=K)`)."""
    var counts = List[Int](length=n_classes, fill=0)
    for i in range(len(codes)):
        counts[codes[i]] += 1
    return counts^
