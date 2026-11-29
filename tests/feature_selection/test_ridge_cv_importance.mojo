from moxie.base import Predictor
from moxie.feature_selection import RidgeCVImportance, SelectFromModel
from moxie.linear_model import RidgeCV, RidgeCVScorer
from numojo import NDArray, array
from std.testing import assert_equal


struct ConstantScore(RidgeCVScorer, Copyable):
    def __init__(out self):
        pass

    def score[dtype: DType, E: Predictor](
        self, estimator: E, X: E.Input, y: NDArray[dtype],
        sample_weight: Optional[NDArray[dtype]],
    ) raises -> Float64:
        return 1.0


def main() raises:
    comptime Model = RidgeCV[DType.float64, ConstantScore]
    comptime Adapter = RidgeCVImportance[DType.float64, ConstantScore]
    var X = array[DType.float64]([0.0, 1.0, 1.0, 0.0, 2.0, 0.0, 3.0, 1.0], [4, 2])
    var y = array[DType.float64]([0.0, 2.0, 4.0, 6.0], [4])
    var selector = SelectFromModel(Adapter(Model(scorer=ConstantScore())), importance_getter="coef_")
    _ = selector.fit(X, y^)
    var fitted = selector.estimator_()
    assert_equal(fitted.model.best_score_[Float64], 1.0)
    assert_equal(fitted.model.alpha_[Float64], 0.1)
    assert_equal(selector.get_support()[List[Bool]], [True, False])
