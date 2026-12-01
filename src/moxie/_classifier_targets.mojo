# SPDX-License-Identifier: BSD-3-Clause
"""Native numeric List storage for classifier component targets."""


struct NumericListTarget[Target: Movable]:
    comptime dtype = (
        DType.float64 if Self.Target == List[Float64] else
        DType.float32 if Self.Target == List[Float32] else
        DType.int32 if Self.Target == List[Int32] else
        DType.uint64 if Self.Target == List[UInt64] else
        DType.bool if Self.Target == List[Scalar[DType.bool]] else DType.int64
    )
    comptime Label = Int if Self.Target == List[Int] else Scalar[Self.dtype]
    comptime supported = Self.Target == List[Self.Label]

    @staticmethod
    def from_array_label[dtype: DType](label: Scalar[dtype]) -> Self.Label:
        """Convert a label after the caller has checked its domain."""
        comptime if Self.Target == List[Int]:
            return rebind[Self.Label](Int(label.cast[DType.int64]()))
        else:
            return rebind[Self.Label](label.cast[Self.dtype]())

    @staticmethod
    def as_float64(label: Self.Label) -> Float64:
        comptime if Self.Target == List[Int]:
            return Float64(rebind[Int](label))
        else:
            return rebind[Scalar[Self.dtype]](label).cast[DType.float64]()


def numeric_list_dtype[Label: Movable]() -> DType:
    """Return `NumericListTarget[List[Label]].dtype` for use in comptime aliases.

    Mojo 1.2 folds a type comparison such as `List[L] == List[Float64]` to
    False when it is reached through a parametric `comptime` alias, even for
    `L = Float64`. The same comparison is correct inside a function, so aliases
    call this instead of naming `NumericListTarget[List[Label]].dtype`.
    """
    return NumericListTarget[List[Label]].dtype
