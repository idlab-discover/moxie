"""Prediction copy routing through direct and nested optional-target pipelines."""
from std.testing import assert_equal, assert_raises, assert_true

from moxie.base import Predictor, UnsupervisedEstimator, clone
from moxie.cluster import DBSCAN, KMeans
from moxie.metadata_routing import MetadataRequest, PredictCopyRequestProvider
from moxie.pipeline import Passthrough, UnsupervisedPipeline, make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import NDArrayStrides, Shape, array
from parity_io import ResultLine
from union_fixtures import TestTransformer
from unsupervised_fixtures import query_data, training_data


struct CopyPredictor(UnsupervisedEstimator, PredictCopyRequestProvider):
    comptime Input = Int
    comptime Target = Int
    comptime Prediction = Int
    comptime Params = NoneType
    var request: MetadataRequest["copy"]

    def __init__(out self) raises:
        self.request = MetadataRequest["copy"]()
        self.request.set("terminal_copy")

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return None

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self()

    def __sklearn_is_fitted__(self) -> Bool:
        return True

    def fit[origin: MutOrigin, x_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Int, y: Optional[Int] = None,
    ) raises -> ref[self] Self:
        return self

    def get_predict_request(self) -> MetadataRequest["copy"]:
        return self.request.copy()

    def predict(self, X: Int) raises -> Int:
        return X

    def predict(self, mut X: Int, *, copy: Optional[Bool]) raises -> Int:
        X += 1 if copy.or_else(True) else 2
        return X


def check_terminal_request() raises:
    var tail = UnsupervisedPipeline(Passthrough[Int](), CopyPredictor())
    var pipe = UnsupervisedPipeline(Passthrough[Int](), tail^)
    _ = pipe.fit(7)
    var query = 7
    assert_equal(pipe.predict(query, metadata={"terminal_copy": False}), 9)
    assert_equal(pipe.predict(query, metadata={"terminal_copy": True}), 8)
    assert_equal(pipe.predict(query), 7)
    assert_equal(query, 7)


def check_dtype[dtype: DType](name: String) raises:
    comptime Scaler = StandardScaler[dtype]
    comptime Clusterer = KMeans[dtype]
    comptime assert not conforms_to(UnsupervisedPipeline[Scaler, DBSCAN[dtype]], Predictor)

    var X = training_data[dtype]()
    var query = query_data[dtype]()
    var centers = array[dtype]([-1, -1, 1, 1], [2, 2])
    var pipe = make_pipeline(Scaler(), Clusterer(2, init=centers^, n_init=1))
    _ = pipe.transformer.set_transform_request(copy="inner_copy")
    var inner = {"inner_copy": False}
    with assert_raises(contains="NotFittedError"):
        _ = pipe.predict(query, metadata=inner)
    _ = pipe.fit(X)
    var direct = pipe.predict(query, metadata=inner)
    comptime assert type_of(direct) == Clusterer.Prediction
    assert_equal(direct.ndim, 1)
    assert_equal(direct.shape[0], query.shape[0])
    assert_equal(pipe.predict(query, metadata={}).tolist(), direct.tolist())

    var nested = make_pipeline(Scaler(), clone(pipe))
    _ = nested.transformer.set_transform_request(copy=True)
    var both = {"copy": True, "inner_copy": False}
    _ = nested.fit(X)
    var prediction = nested.predict(query, metadata=both)
    var fresh = clone(nested)
    with assert_raises(contains="NotFittedError"):
        _ = fresh.predict(query, metadata=both)
    _ = fresh.fit(X)
    assert_equal(fresh.predict(query, metadata=both).tolist(), prediction.tolist())
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.predict(query, metadata={"unknown": True})
    with assert_raises(contains="ValueError"):
        _ = nested.predict(array[dtype]([1, 2, 3], [3, 1]), metadata=both)
    _ = nested.transformer.set_transform_request(copy=False)
    with assert_raises(contains="unexpected metadata keys"):
        _ = nested.predict(query, metadata={"copy": False})
    _ = nested.transformer.set_transform_request(copy=None)
    with assert_raises(contains="UnsetMetadataPassedError"):
        _ = nested.predict(query, metadata={"copy": False})

    var line = ResultLine(name)
    line.add("direct", direct)
    line.add("nested", prediction)
    line.add("query_after", query)
    line.emit()

    # The mutable fixture changes the first feature enough to change a label.
    var probe = TestTransformer[dtype, routed_copy=True]()
    probe.copy_request.set("shift_copy")
    var mutable_prefix = make_pipeline(probe^, clone(pipe))
    _ = mutable_prefix.fit(X)
    var backing = array[dtype]([0, -4, -2, 0, 5, 2, 0, 0, 18], [9])
    var view = backing.view_with_layout(Shape(3, 2), NDArrayStrides(3, 1), 1)
    var snapshot = backing.tolist()
    var shifted = query.copy()
    shifted.itemset(0, shifted.item(0) + 100)
    var expected = mutable_prefix.predict(shifted).tolist()
    assert_true(expected != mutable_prefix.predict(view).tolist())
    assert_equal(mutable_prefix.predict(
        view, metadata={"shift_copy": False, "inner_copy": False},
    ).tolist(), expected)
    assert_equal(backing.tolist(), snapshot)


def main() raises:
    check_terminal_request()
    check_dtype[DType.float32]("float32")
    check_dtype[DType.float64]("float64")
