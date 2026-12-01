"""Scalar signed-log determinant result; not a pseudo-determinant."""


@fieldwise_init
struct SignedLogDet(Copyable, Movable):
    var sign: Int
    var logabsdet: Float64
