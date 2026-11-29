"""Numeric array targets for native callable SVM kernels."""

import numojo as nm
from moxie.base import clone
from moxie.svm import NuSVC, NuSVR, SVC, SVR
from moxie.svm._contracts import Dense, KernelProvider
from std.testing import assert_equal, assert_raises


struct LinearKernel(KernelProvider):
    def __init__(out self):
        pass

    def evaluate(self, X: Dense, training: Dense) raises -> Dense:
        return X @ training.T()


def main() raises:
    var X = nm.zeros[DType.float64](nm.Shape(8, 2))
    var labels = nm.full[DType.int32](nm.Shape(16), -99)
    var targets = nm.full[DType.float32](nm.Shape(16), Float32(Float64("nan")))
    var weights = nm.zeros[DType.float64](nm.Shape(8))
    for row in range(8):
        var position = Float64(row) - 3.5
        var group = row % 2
        X[nm.Item(row, 0)] = position
        X[nm.Item(row, 1)] = Float64(group)
        labels[nm.Item(2 * row + 1)] = 3 if row >= 4 else -2
        targets[nm.Item(2 * row + 1)] = Float32(2.0 * position + Float64(group) * 0.25)
        weights[nm.Item(row)] = Float64(row + 1)

    var y = labels.view_with_layout(nm.Shape(8), nm.NDArrayStrides(2), 1)
    var regression = targets.view_with_layout(nm.Shape(8), nm.NDArrayStrides(2), 1)
    var adjusted = y.contiguous()
    adjusted[nm.Item(1)] = 3
    adjusted[nm.Item(5)] = -2
    var short = y.view_with_layout(nm.Shape(7), nm.NDArrayStrides(2), 0)
    var sample_weight = Optional(weights^)
    check_targets(X, X, y, regression, adjusted, short, sample_weight)
    check_targets(X, X.astype[DType.float32](), y, regression, adjusted, short, sample_weight)


@no_inline
def check_targets[dtype: DType](
    X: Dense,
    features: nm.NDArray[dtype],
    y: nm.NDArray[DType.int32],
    regression: nm.NDArray[DType.float32],
    adjusted: nm.NDArray[DType.int32],
    short: nm.NDArray[DType.int32],
    sample_weight: Optional[Dense],
) raises:
    var kernel = LinearKernel()
    var svc = SVC(kernel="callable", random_state=0, tol=1e-9)
    var nu_svc = NuSVC(kernel="callable", nu=0.25, random_state=0, tol=1e-9)
    var svr = SVR(kernel="callable", tol=1e-9)
    var nu_svr = NuSVR(kernel="callable", nu=0.25, tol=1e-9)

    with assert_raises(contains="NotFittedError"):
        _ = svc.score(features, y, kernel)
    with assert_raises(contains="NotFittedError"):
        _ = nu_svr.score(features, regression, kernel)
    var svc_prediction = svc.fit_with_kernel(
        features, y, kernel, sample_weight=sample_weight,
    ).predict(X, kernel)
    var nu_svc_prediction = nu_svc.fit_with_kernel(
        features, y, kernel, sample_weight=sample_weight,
    ).predict(X, kernel)
    var svr_prediction = svr.fit_with_kernel(
        features, regression, kernel, sample_weight=sample_weight,
    ).predict(X, kernel)
    var nu_svr_prediction = nu_svr.fit_with_kernel(
        features, regression, kernel, sample_weight=sample_weight,
    ).predict(X, kernel)

    with assert_raises(contains="expected matching rank-1 vector"):
        _ = nu_svc.fit_with_kernel(features, short, kernel)
    assert_equal(nu_svc.predict(X, kernel), nu_svc_prediction)
    with assert_raises(contains="expected matching rank-1 vector"):
        _ = svr.fit_with_kernel(features, short, kernel)
    with assert_raises(contains="NotFittedError"):
        _ = clone(svc).score(features, y, kernel)

    # Use adjusted labels and integer regression targets for nontrivial scoring.
    print(
        "SVC", svc.score(features, y, kernel),
        svc.score(features, adjusted, kernel, sample_weight),
    )
    print(
        "NuSVC", nu_svc.score(features, y, kernel),
        nu_svc.score(features, adjusted, kernel, sample_weight),
    )
    print(
        "SVR", svr.score(features, regression, kernel),
        svr.score(features, y, kernel, sample_weight),
    )
    print(
        "NuSVR", nu_svr.score(features, regression, kernel),
        nu_svr.score(features, y, kernel, sample_weight),
    )
    for row in range(8):
        print(
            svc_prediction[row], nu_svc_prediction[row],
            svr_prediction.item(row), nu_svr_prediction.item(row),
        )
