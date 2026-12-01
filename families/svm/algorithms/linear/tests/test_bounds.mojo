import numojo as nm
from std.testing import assert_equal, assert_true, assert_raises
from std.math import abs
from moxie.svm import l1_min_c, LinearSVC

def check_strided_features() raises:
    var backing = nm.full[DType.float32](nm.Shape(5, 6), 10.0)
    var view = backing.view_with_layout(
        nm.Shape(4, 2), nm.NDArrayStrides(-6, 2), 19,
    )
    var labels: List[Float64] = [0, 0, 1, 1]
    for row in range(4):
        view[nm.Item(row, 0)] = 2 * Float32(row) - 3
        view[nm.Item(row, 1)] = Float32(row % 2)
    var bound = l1_min_c(view, labels)
    assert_equal(bound, 0.0625)
    print("BOUND float32-list", bound)

    var wide_backing = nm.zeros[DType.uint64](nm.Shape(8))
    var wide = wide_backing.view_with_layout(
        nm.Shape(4), nm.NDArrayStrides(-2), 7,
    )
    var low = UInt64(1) << 63
    for row in range(4):
        wide[nm.Item(row)] = low + UInt64(row >= 2)
    bound = l1_min_c(view, wide, loss="log", fit_intercept=False)
    assert_equal(bound, 0.25)
    print("BOUND float32-uint64", bound)

    var boolean = nm.zeros[DType.bool](nm.Shape(4))
    boolean[nm.Item(2)] = True
    boolean[nm.Item(3)] = True
    var double_backing = backing.astype[DType.float64]()
    var dense = double_backing.view_with_layout(
        nm.Shape(4, 2), nm.NDArrayStrides(-6, 2), 19,
    )
    bound = l1_min_c(dense, boolean)
    assert_equal(bound, 0.0625)
    print("BOUND float64-bool", bound)

    var ranks = nm.zeros[DType.int64](nm.Shape(4, 1))
    with assert_raises(contains="matching rank-1 vector"):
        _ = l1_min_c(dense, ranks)
    var short = nm.zeros[DType.int64](nm.Shape(3))
    with assert_raises(contains="matching rank-1 vector"):
        _ = l1_min_c(dense, short)
    var continuous = nm.full[DType.float32](nm.Shape(4), 0.5)
    with assert_raises(contains="finite discrete labels"):
        _ = l1_min_c(dense, continuous)


def main() raises:
    check_strided_features()
    var x = nm.zeros[DType.float64](nm.Shape(4,1))
    var y: List[Float64] = [0,0,1,1]
    for i in range(4):
        x.unsafe_set(i, Float64(i)-1.5)
    assert_equal(l1_min_c(x,y),0.125)
    assert_equal(l1_min_c(x,y,loss="log"),0.5)
    assert_equal(l1_min_c(x.astype[DType.float32](),y),0.125)
    var model = LinearSVC(penalty="l1",dual=False,C=0.124,random_state=0,tol=1e-10)
    _ = model.fit(x,y)
    assert_equal(model.coef_.unsafe_get(0),0.0)
    model.C = 0.126
    _ = model.fit(x,y)
    assert_true(abs(model.coef_.unsafe_get(0))>0)
    var zero = nm.zeros[DType.float64](nm.Shape(4,1))
    with assert_raises():
        _ = l1_min_c(zero,y)
    with assert_raises():
        _ = l1_min_c(x,y,loss="hinge")
    var one: List[String] = ["a","a","a","a"]
    assert_equal(l1_min_c(zero,one),0.125)
    print("PASS l1_min_c threshold and invalid inputs")
