"""Keyword updates where omission preserves a value and an explicit None clears it."""


struct ParameterUpdate[T: Copyable & Deinitable](Copyable, Movable, Defaultable):
    """Distinguish an omitted keyword from an explicit None."""

    var supplied: Bool
    var value: Optional[Self.T]

    @implicit
    def __init__(out self, var value: Self.T):
        self.supplied = True
        self.value = value^

    @implicit
    def __init__(out self, var value: Optional[Self.T]):
        self.supplied = True
        self.value = value^

    @implicit
    def __init__(out self, value: NoneType._mlir_type):
        self.supplied = True
        self.value = None
