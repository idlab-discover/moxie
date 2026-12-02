from numojo import zeros, Shape
from std.testing import assert_equal, assert_true
from std.math import isnan
from moxie.preprocessing._moments import MomentsStateV1, update_moments_weighted, MOMENTS_API_VERSION
from moxie.preprocessing._contracts import FeatureMoments
from moxie.preprocessing._metadata import FeatureNames
from moxie.preprocessing._validation import validate_dense
from moxie.utils.validation import FittedState
from moxie.utils.extmath import sum_axis2d

def main() raises:
    var x = zeros[DType.float64](Shape(2, 1))
    var w = zeros[DType.float64](Shape(2))
    x.unsafe_set(0, 1)
    x.unsafe_set(1, 2)
    w.unsafe_set(0, 1)
    w.unsafe_set(1, -1)
    validate_dense(x)
    var names = FeatureNames()
    names.record_fit(2, 1)
    var outputs = names.get_feature_names_out()
    assert_equal(outputs[0], 'x0')
    var s = MomentsStateV1(1)
    s.count.unsafe_set(0, 1)
    update_moments_weighted(x, w, s, tile_rows=1)
    assert_equal(s.mean.unsafe_get(0), -1)
    assert_equal(s.new_sum.unsafe_get(0), -1)
    assert_true(isnan(s.variance.unsafe_get(0)))
    var snapshot = FeatureMoments(s.count, s.mean, s.variance)
    s.mean.unsafe_set(0, 999)
    assert_equal(snapshot.mean.unsafe_get(0), -1)
    var sums = sum_axis2d(x, 0)
    assert_equal(sums.unsafe_get(0), 3)
    assert_equal(MOMENTS_API_VERSION, 1)
    print('PASS isolated consumer a: signed batch mean -1; scaffold composes')
