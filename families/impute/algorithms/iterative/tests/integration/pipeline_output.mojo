import numojo as nm
from std.testing import assert_equal, assert_false, assert_true
from moxie import clone
from moxie.base import ConfigurableTransformOutput
from moxie.compose import ColumnTable
from moxie.dummy import DummyRegressor
from moxie.impute import IterativeImputer, SimpleImputer
from moxie.pipeline import make_pipeline


comptime Array = nm.NDArray[DType.float64]
comptime Table = ColumnTable[DType.float64]


def emit(table: Table) raises:
    ref values = table.values()
    print(values.shape[0], values.shape[1])
    for label in table.schema().names:
        print(label)
    for i in range(values.size):
        print(values.unsafe_get(i))


def main() raises:
    var X = nm.array[DType.float64]([2, 1, 4, Float64("nan"), 6, 5], [3, 2])
    var y = nm.array[DType.float64]([1, 2, 3], [3])

    var transforms = make_pipeline(IterativeImputer(max_iter=0), SimpleImputer())
    _ = transforms.set_output(transform="table")
    var fresh = clone(transforms)
    assert_false(fresh.__sklearn_is_fitted__())
    var training = fresh.fit_transform_output(X)
    emit(training[Table])
    var prefix = fresh.transformer.transform_output(X)
    emit(prefix[Table])
    var retained = fresh.set_output(transform=None).transform_output(X)
    emit(retained[Table])
    _ = fresh.set_output(transform="default")
    assert_true(fresh.transform_output(X).isa[Array]())
    assert_true(fresh.transformer.transform_output(X).isa[Array]())

    var predictive = make_pipeline(
        IterativeImputer(max_iter=0), SimpleImputer(), DummyRegressor(),
    )
    comptime assert not conforms_to(type_of(predictive), ConfigurableTransformOutput)
    _ = predictive.set_output(transform="table").fit(X, y)
    var first = predictive.transformer.transform_output(X)
    emit(first[Table])
    var second = predictive.estimator.transformer.transform_output(first[Table].values())
    emit(second[Table])
    var predictions = predictive.predict(X)
    assert_equal(predictions.size, y.size)
    for i in range(predictions.size):
        print(predictions.unsafe_get(i))
    _ = predictive.set_output(transform="default")
    assert_true(predictive.transformer.transform_output(X).isa[Array]())
    assert_true(predictive.estimator.transformer.transform_output(X).isa[Array]())

    var nested_prefix = make_pipeline(transforms^, DummyRegressor())
    _ = nested_prefix.set_output(transform="table").fit(X, y)
    assert_true(nested_prefix.transformer.transform_output(X).isa[Table]())
    assert_true(nested_prefix.transformer.transformer.transform_output(X).isa[Table]())
