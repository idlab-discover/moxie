"""Verify that the SVM importance adapters resolve in an isolated assembly."""
import numojo as nm
from moxie.feature_selection import NuSVCImportance, RFE, SVCImportance, SelectFromModel
from moxie.svm import NuSVC, SVC
from std.testing import assert_equal


def main() raises:
    var X = nm.array[DType.float32]([-2, 0, 2, 0, -3, 1, 3, 1], [4, 2])
    var y: List[String] = ["z", "a", "z", "a"]
    var svc = SelectFromModel(SVCImportance[String, DType.float32](SVC[String](kernel="linear")))
    assert_equal(svc.fit_transform(X, y.copy()).shape[1], 1)

    var nu_svc = RFE(NuSVCImportance[String, DType.float32](NuSVC[String](kernel="linear")))
    _ = nu_svc.fit(X, y)
    assert_equal(nu_svc.support_(), [True, False])
    assert_equal(nu_svc.classes_(), ["a", "z"])
    assert_equal(nu_svc.predict(X), y)
