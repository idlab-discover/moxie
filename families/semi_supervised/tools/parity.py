"""Compare native estimators with exact local sklearn algorithm sources."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import runpy
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.exceptions import UnsetMetadataPassedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.metadata_routing import process_routing
from check import ROOT, assemble, compile_file, run

REFERENCE = ROOT.parents[2] / 'scikit-learn'
REVISION = '4358542a1bd39af2e7e1cbace8b9fed067473c5b'
OUT = ROOT / 'builds/parity'
LOGISTIC_SEED = 2801
IRIS_DATA = 'sklearn/datasets/data/iris.csv'
RELEASE_HIGHLIGHT = 'examples/release_highlights/plot_release_highlights_0_24_0.py'
RELEASE_HIGHLIGHT_SEED = 42
NEWSGROUPS_GALLERY = 'examples/semi_supervised/plot_semi_supervised_newsgroups.py'
TEXT_SOURCE = 'sklearn/feature_extraction/text.py'
TEXT_WEIGHT_TOLERANCE = 3e-15
LDA_PROBABILITY_TOLERANCE = 1e-10
LOGISTIC_TOLERANCES = {
    'float64': {'probability': 2e-5, 'decision_or_log_probability': 1e-4},
    'float32': {'probability': 9e-4, 'decision_or_log_probability': 3e-3},
}
CALIBRATED_SVC_SEED = 2802
# LIBSVM kernel arithmetic and the calibration optimizer differ at low bits.
CALIBRATED_SVC_TOLERANCE = 3e-5
CALIBRATED_NUMERIC_SEED = 2804
# Calibration's sigmoid optimizer can stop at slightly different iterates.
CALIBRATED_NUMERIC_TOLERANCE = 3e-5
DIRECT_SVC_SEED = 2803
DIRECT_SVC_TOLERANCE = 3e-5
BERNOULLI_PROBABILITY_TOLERANCE = 2e-9
NEIGHBORS_PROBABILITY_TOLERANCE = 1e-12
NEIGHBORS_CLASSIFICATION = 'sklearn/neighbors/_classification.py'
NEIGHBORS_BASE = 'sklearn/neighbors/_base.py'
GRAPH_ROUTING_SOURCES = (
    'sklearn/base.py', 'sklearn/pipeline.py', 'sklearn/preprocessing/_data.py',
    'sklearn/utils/_metadata_requests.py', 'sklearn/utils/metadata_routing.py',
)


def pinned_source(relative):
    path = REFERENCE / relative
    expected = subprocess.check_output(['git', '-C', str(REFERENCE), 'show', REVISION + ':' + relative])
    if path.read_bytes() != expected:
        raise RuntimeError(f'reference source drift: {relative}')
    return path


def reference(name, relative):
    path = pinned_source(relative)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def literal(value):
    if not np.isfinite(value):
        return f'Float64("{float(value)}")'
    result = format(float(value), '.17g')
    return result if '.' in result or 'e' in result else result + '.0'


def array(name, values, dtype='float64'):
    values = np.asarray(values)
    entries = ', '.join(literal(v) for v in values.ravel())
    return [f'    var {name} = zeros[DType.{dtype}](Shape({values.shape[0]}, {values.shape[1]}))',
            f'    var {name}_values = List[Float64]([{entries}])',
            f'    for i in range(len({name}_values)):',
            f'        {name}.unsafe_set(i, {name}_values[i].cast[DType.{dtype}]())']


def check_array(name, expected, tolerance):
    expected = np.asarray(expected)
    entries = ', '.join(literal(v) for v in expected.ravel())
    return [f'    check_matrix({name}, List[Float64]([{entries}]), {expected.shape[0]}, {expected.shape[1]}, {tolerance})']


def check_labels(name, expected, probabilities, classes, tolerance):
    probabilities = np.asarray(probabilities)
    entries = ', '.join(literal(v) for v in probabilities.ravel())
    return [f'    check_labels({name}, {ints(expected)}, List[Float64]([{entries}]), {ints(classes)}, {tolerance})']


def ints(values):
    return 'List[Int]([' + ', '.join(str(int(v)) for v in values) + '])'


UNSCORED_CLASSIFIER_FIXTURE = '''
from numojo import Item, Strides
from numax.core.libm import log
from moxie.base import (
    LogProbabilityPredictor, Predictor, ProbabilityAvailability, ProbabilityPredictor,
    SupervisedEstimator, SupervisedScorer,
)
from moxie.metadata_routing import FitScoreMetadataRequest, FitScoreMetadataRequestProvider
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised._self_training import LogProbabilityEstimatorAdapter

@fieldwise_init
struct UnscoredClassifier[
    can_predict: Bool = True, dtype: DType = DType.float64, can_score: Bool = False,
    float32_response_list: Bool = False, L: Copyable & Comparable & Deinitable = Int,
](
    SupervisedEstimator, ProbabilityAvailability where can_predict, Copyable,
    LogProbabilityPredictor where can_predict,
    SupervisedScorer where can_score, FitScoreMetadataRequestProvider where can_score,
):
    comptime Model = LabelPropagation[Self.dtype, RBFAffinity[Self.dtype], Self.L]
    comptime Input = Self.Model.Input
    comptime Target = Self.Model.Target
    comptime Prediction = Self.Model.Prediction
    comptime Probabilities = (
        List[NDArray[DType.float32]] if Self.float32_response_list else Self.Model.Probabilities
    )
    comptime Params = Self.Model.Params
    comptime SampleWeight = NDArray[DType.float64]
    var model: Self.Model
    var expose_probabilities: Bool

    def get_params(self, deep: Bool = True) raises -> Self.Params:
        return self.model.get_params(deep)

    def set_params[origin: MutOrigin, params_origin: ImmOrigin](
        ref[origin] self, ref[params_origin] params: Self.Params,
    ) raises -> ref[self] Self:
        _ = self.model.set_params(params)
        return self

    def __sklearn_clone__(self) raises -> Self:
        return Self(self.model.__sklearn_clone__(), self.expose_probabilities)

    def __sklearn_is_fitted__(self) -> Bool:
        return self.model.__sklearn_is_fitted__()

    def fit[origin: MutOrigin, x_origin: ImmOrigin, y_origin: ImmOrigin](
        ref[origin] self, ref[x_origin] X: Self.Input, ref[y_origin] y: Self.Target,
    ) raises -> ref[self] Self:
        _ = self.model.fit(X, y)
        return self

    def predict(self, X: Self.Input) raises -> Self.Prediction where Self.can_predict:
        return self.model.predict(X)

    def has_predict_proba(self) raises -> Bool where Self.can_predict:
        return self.expose_probabilities and self.__sklearn_is_fitted__()

    def predict_proba(self, X: Self.Input) raises -> Self.Probabilities:
        # Exercise whether the caller honors availability before delegation.
        return Self._probability_output(self.model.predict_proba(X))

    def predict_log_proba(self, X: Self.Input) raises -> Self.Probabilities where Self.can_predict:
        var result = self.model.predict_proba(X)
        for i in range(result.size):
            result.unsafe_set(i, log(result.unsafe_get(i)))
        return Self._probability_output(result^)

    @staticmethod
    def _probability_output(var values: Self.Model.Probabilities) raises -> Self.Probabilities:
        comptime if Self.float32_response_list:
            var result = List[NDArray[DType.float32]]()
            result.append(values.astype[DType.float32]())
            return rebind_var[Self.Probabilities](result^)
        else:
            return rebind_var[Self.Probabilities](values^)

    def get_metadata_routing(self) -> FitScoreMetadataRequest where Self.can_score:
        return self.model.get_metadata_routing()

    def score(
        self, X: Self.Input, y: Self.Target, sample_weight: Optional[Self.SampleWeight] = None,
    ) raises -> Float64 where Self.can_score:
        if not sample_weight:
            return self.model.score(X, y)
        var weights = List[Float64](capacity=len(y))
        for i in range(len(y)):
            weights.append(sample_weight.value()[Item(i)])
        return self.model.score(X, y, weights^)

comptime WideWeightClassifier = UnscoredClassifier[True, DType.float32, True]

def wide_weight_classes(base: WideWeightClassifier) raises -> WideWeightClassifier.Target:
    return base.model.get_classes()

def unscored_classes(base: UnscoredClassifier[]) raises -> UnscoredClassifier[].Target:
    return base.model.get_classes()

def unscored_proba(base: UnscoredClassifier[], X: UnscoredClassifier[].Input) raises -> UnscoredClassifier[].Probabilities:
    return base.predict_proba(X)

def unscored_proba_disabled(base: UnscoredClassifier[]) -> Bool:
    return False

def unscored_log_proba_available(base: UnscoredClassifier[]) -> Bool:
    return base.__sklearn_is_fitted__()

@fieldwise_init
struct LogOnlyAdapter(LogProbabilityEstimatorAdapter):
    comptime Input = NDArray[DType.float64]
    comptime Label = Int
    var graph: LabelPropagation[]

    def clone_unfitted(self) raises -> Self:
        return Self(self.graph.__sklearn_clone__())

    def fit(mut self, X: Self.Input, y: List[Int]) raises:
        _ = self.graph.fit(X, y)

    def classes(self) raises -> List[Int]:
        return self.graph.get_classes()

    def has_predict_proba(self) -> Bool:
        return False

    def predict_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        raise Error("probability inference is disabled")

    def has_predict_log_proba(self) -> Bool:
        return self.graph.__sklearn_is_fitted__()

    def predict_log_proba(self, X: Self.Input) raises -> NDArray[DType.float64]:
        var result = self.graph.predict_proba(X)
        for i in range(result.size):
            result.unsafe_set(i, log(result.unsafe_get(i)))
        return result^

comptime UnscoredSelfTraining = SelfTrainingClassifier[NumericClassifierAdapter[UnscoredClassifier[]]]
comptime Float32ListResponseClassifier = UnscoredClassifier[True, DType.float32, float32_response_list=True]

def float32_list_classes(base: Float32ListResponseClassifier) raises -> Float32ListResponseClassifier.Target:
    return base.model.get_classes()

comptime ProbabilityOnlyClassifier = UnscoredClassifier[False]

def probability_only_classes(base: ProbabilityOnlyClassifier) raises -> ProbabilityOnlyClassifier.Target:
    return base.model.get_classes()

def probability_only_proba(base: ProbabilityOnlyClassifier, X: ProbabilityOnlyClassifier.Input) raises -> ProbabilityOnlyClassifier.Probabilities:
    return base.predict_proba(X)

def probability_only_available(base: ProbabilityOnlyClassifier) -> Bool:
    return base.expose_probabilities and base.__sklearn_is_fitted__()

comptime Float32ProbabilityBase = UnscoredClassifier[False, DType.float32]
comptime Float32ProbabilityAdapter = NumericClassifierAdapter[Float32ProbabilityBase, DType.float32]
comptime Float32ProbabilityTraining = SelfTrainingClassifier[Float32ProbabilityAdapter]

def float32_classes(base: Float32ProbabilityBase) raises -> Float32ProbabilityBase.Target:
    return base.model.get_classes()

def float32_probabilities(
    base: Float32ProbabilityBase, X: Float32ProbabilityBase.Input,
) raises -> NDArray[DType.float32]:
    var probabilities = base.predict_proba(X)
    var rows = probabilities.shape[0]
    var columns = probabilities.shape[1]
    var padded = zeros[DType.float32](Shape(rows, columns * 2))
    for i in range(probabilities.size):
        padded.unsafe_set(2 * i + 1, probabilities.unsafe_get(i).cast[DType.float32]())
    return padded.view_with_layout(Shape(rows, columns), Strides(columns * 2, 2), 1)

def float32_available(base: Float32ProbabilityBase) -> Bool:
    return base.expose_probabilities and base.__sklearn_is_fitted__()
'''


def unscored_classifier_cases(training, graph):
    from sklearn.base import BaseEstimator
    from sklearn.utils.metaestimators import available_if

    class ProbabilityOnlyClassifier(BaseEstimator):
        def __init__(self, gamma=2.0):
            self.gamma = gamma

        def fit(self, X, y):
            self.model_ = graph.LabelPropagation(gamma=self.gamma).fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict_proba(self, X):
            return self.model_.predict_proba(X)

    class ConditionalProbabilityOnlyClassifier(ProbabilityOnlyClassifier):
        def __init__(self, gamma=2.0, expose_probabilities=True):
            super().__init__(gamma)
            self.expose_probabilities = expose_probabilities

        @available_if(lambda self: self.expose_probabilities and hasattr(self, 'model_'))
        def predict_proba(self, X):
            return super().predict_proba(X)

    class UnscoredClassifier(ConditionalProbabilityOnlyClassifier):
        @available_if(lambda self: self.expose_probabilities and hasattr(self, 'model_'))
        def predict_log_proba(self, X):
            return np.log(super().predict_proba(X))

        def predict(self, X):
            return self.model_.predict(X)

    class LogOnlyClassifier(UnscoredClassifier):
        @available_if(lambda self: False)
        def predict_proba(self, X):
            return self.model_.predict_proba(X)

        @available_if(lambda self: hasattr(self, 'model_'))
        def predict_log_proba(self, X):
            return np.log(self.model_.predict_proba(X))

    class LogOnlyWithoutPredict(LogOnlyClassifier):
        @available_if(lambda self: False)
        def predict(self, X):
            return super().predict(X)

    X = np.array([[-2.], [-1.9], [-1.8], [1.8], [1.9], [2.]])
    query = np.array([[-1.5], [-0.2], [0.2], [1.5]])
    targets = [7, 7, -1, -1, 3, 3]
    refit_targets = [11, 11, -1, -1, 3, 3]
    model = make_pipeline(StandardScaler(), training.SelfTrainingClassifier(UnscoredClassifier()))
    assert not hasattr(model, 'predict_proba')
    assert not hasattr(model, 'predict_log_proba')
    model.fit(X, targets)
    assert hasattr(model, 'predict_proba')
    assert hasattr(model, 'predict_log_proba')
    assert not hasattr(model, 'score')
    assert model[-1].termination_condition_ == 'all_labeled'

    name = 'self_training_pipeline_without_score'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    lines += [
        '    var estimator = UnscoredClassifier(LabelPropagation(gamma=2.0), True)',
        '    var base = NumericClassifierAdapter(estimator^, unscored_classes)',
        '    var model = SelfTrainingClassifier[type_of(base)](base^)',
        '    var pipe = make_pipeline(StandardScaler(), model^)',
        '    comptime assert conforms_to(type_of(pipe), ProbabilityPredictor)',
        '    comptime assert not conforms_to(type_of(pipe), SupervisedScorer)',
        '    assert_equal(pipe.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = pipe.predict_proba(query)',
        f'    _ = pipe.fit(X, {ints(targets)})',
        '    assert_true(pipe.has_predict_proba())',
        f'    assert_equal(pipe.estimator.classes_, {ints(model.classes_)})',
        f'    assert_equal(pipe.estimator.n_iter_, {model[-1].n_iter_})',
        f'    assert_equal(pipe.estimator.labeled_iter_, {ints(model[-1].labeled_iter_)})',
        '    assert_equal(pipe.estimator.termination_condition_, "all_labeled")',
        f'    assert_equal(pipe.predict(query), {ints(model.predict(query))})',
    ]
    lines += check_array('pipe.predict_proba(query)', model.predict_proba(query), 2e-9)
    lines += check_array('pipe.predict_log_proba(query)', model.predict_log_proba(query), 2e-9)
    lines += [
        '    var cloned = pipe.__sklearn_clone__()',
        '    assert_equal(cloned.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.predict(query)',
        f'    _ = cloned.fit(X, {ints(targets)})',
        f'    _ = cloned.fit(X, {ints(refit_targets)})',
        f'    assert_equal(pipe.estimator.classes_, {ints(model.classes_)})',
    ]
    model.fit(X, refit_targets)
    lines += [
        f'    assert_equal(cloned.estimator.classes_, {ints(model.classes_)})',
        f'    assert_equal(cloned.predict(query), {ints(model.predict(query))})',
    ]
    yield name, '\n'.join(lines)
    disabled = training.SelfTrainingClassifier(UnscoredClassifier(expose_probabilities=False))
    try:
        disabled.fit(X, targets)
    except AttributeError:
        pass
    else:
        raise AssertionError('pseudo-labeling requires an available predict_proba method')
    disabled.set_params(max_iter=0).fit(X, targets)
    assert not hasattr(disabled, 'predict_proba')
    assert not hasattr(disabled, 'predict_log_proba')
    name = 'self_training_respects_unavailable_probabilities'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    lines += [
        '    var estimator = UnscoredClassifier(LabelPropagation(gamma=2.0), False)',
        '    var base = NumericClassifierAdapter(estimator^, unscored_classes)',
        '    var model = SelfTrainingClassifier[type_of(base)](base^)',
        '    with assert_raises(contains="fitted estimator does not expose predict_proba"):',
        f'        _ = model.fit(X, {ints(targets)})',
        '    assert_equal(model.__sklearn_is_fitted__(), False)',
        '    var params = model.get_params()',
        '    params.max_iter = Optional(0)',
        f'    _ = model.set_params(params).fit(X, {ints(targets)})',
        '    assert_equal(model.has_predict_proba(), False)',
        '    with assert_raises(contains="fitted estimator does not expose predict_proba"):',
        '        _ = model.predict_proba(query)',
        '    with assert_raises(contains="fitted estimator does not expose predict_log_proba"):',
        '        _ = model.predict_log_proba(query)',
        f'    assert_equal(model.predict(query), {ints(disabled.predict(query))})',
    ]
    yield name, '\n'.join(lines)
    yield nested_unscored_classifier_case(training, UnscoredClassifier, X, query, targets)
    yield float32_response_list_case(training, UnscoredClassifier, X, query, targets, refit_targets)
    yield from threshold_precision_cases(training, UnscoredClassifier)
    yield nested_log_only_case(training, LogOnlyClassifier, X, query, targets)
    yield nested_log_only_case(training, LogOnlyClassifier, X, query, targets, independent_native_check=True)
    yield nested_log_only_case(training, LogOnlyWithoutPredict, X, query, targets, can_predict=False)
    yield probability_only_classifier_case(training, ConditionalProbabilityOnlyClassifier, X, query, targets)
    yield nested_float32_probability_case(training, ConditionalProbabilityOnlyClassifier, X, query, targets, refit_targets)
    yield float64_score_weight_case(training, graph, X, query, targets)


def float32_response_list_case(training, base, X, query, targets, refit_targets):
    from sklearn.utils.metaestimators import available_if

    class Float32ResponseClassifier(base):
        @available_if(lambda self: self.expose_probabilities and hasattr(self, 'model_'))
        def predict_proba(self, X):
            return self.model_.predict_proba(X).astype(np.float32)

        @available_if(lambda self: self.expose_probabilities and hasattr(self, 'model_'))
        def predict_log_proba(self, X):
            return np.log(self.model_.predict_proba(X)).astype(np.float32)

    X, query = X.astype(np.float32), query.astype(np.float32)
    model = make_pipeline(StandardScaler(), training.SelfTrainingClassifier(Float32ResponseClassifier()))
    model.fit(X, targets)
    refit = sklearn.base.clone(model).fit(X, refit_targets)
    fitted = model[-1]
    assert fitted.termination_condition_ == 'all_labeled'
    name = 'self_training_pipeline_with_float32_response_lists'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, 'float32') + array('query', query, 'float32')
    lines += [
        '    var native = Float32ListResponseClassifier(LabelPropagation[DType.float32](gamma=2.0), True)',
        '    var base = NumericClassifierAdapter(native^, float32_list_classes)',
        '    var model = SelfTrainingClassifier(base^)',
        '    var pipe = make_pipeline(StandardScaler[DType.float32](), model^)',
        '    assert_equal(pipe.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = pipe.predict_proba(query)',
        f'    _ = pipe.fit(X, {ints(targets)})',
        '    assert_true(pipe.has_predict_proba())',
        f'    assert_equal(pipe.estimator.get_classes(), {ints(fitted.classes_)})',
        f'    assert_equal(pipe.estimator.labeled_iter_, {ints(fitted.labeled_iter_)})',
        f'    assert_equal(pipe.estimator.n_iter_, {fitted.n_iter_})',
        f'    assert_equal(pipe.estimator.termination_condition_, "{fitted.termination_condition_}")',
        f'    assert_equal(pipe.predict(query), {ints(model.predict(query))})',
    ]
    lines += check_array('pipe.predict_proba(query)', model.predict_proba(query), 1e-7)
    lines += check_array('pipe.predict_log_proba(query)', model.predict_log_proba(query), 1e-5)
    lines += [
        '    var cloned = pipe.__sklearn_clone__()',
        '    assert_equal(cloned.has_predict_proba(), False)',
        f'    _ = cloned.fit(X, {ints(refit_targets)})',
        f'    assert_equal(cloned.estimator.get_classes(), {ints(refit.classes_)})',
        f'    assert_equal(cloned.predict(query), {ints(refit.predict(query))})',
        f'    assert_equal(pipe.estimator.get_classes(), {ints(model.classes_)})',
    ]
    lines += check_array('cloned.predict_proba(query)', refit.predict_proba(query), 1e-7)
    return name, '\n'.join(lines)


def threshold_precision_cases(training, graph_classifier):
    from sklearn.linear_model import LogisticRegression

    for relative in ('sklearn/linear_model/_logistic.py', 'sklearn/linear_model/_base.py'):
        installed = Path(sklearn.__file__).parent.parent / relative
        if installed.read_bytes() != pinned_source(relative).read_bytes():
            raise RuntimeError(f'support wheel source drift: {relative}')

    class Float32Classifier(graph_classifier):
        def predict_proba(self, X):
            return super().predict_proba(X).astype(np.float32)

    nb = reference('reference_nb', 'sklearn/naive_bayes.py')
    X = np.array([[-2.], [-1.], [1.], [2.], [0.]], dtype=np.float32)
    y = np.array([2, 2, 7, 7, -1])
    cases = (
        ('native_float32_list', Float32Classifier(), [
            '    var native = Float32ListResponseClassifier(LabelPropagation[DType.float32](gamma=2.0), True)',
            '    var adapter = NumericClassifierAdapter(native^, float32_list_classes)',
        ], False),
        ('explicit_float32_reader', Float32Classifier(), [
            '    var native = Float32ProbabilityBase(LabelPropagation[DType.float32](gamma=2.0), True)',
            '    var adapter = Float32ProbabilityAdapter(native^, float32_classes, float32_probabilities)',
        ], False),
        ('nested_float32_reader', Float32Classifier(), [
            '    var native = Float32ProbabilityBase(LabelPropagation[DType.float32](gamma=2.0), True)',
            '    var reader = Float32ProbabilityAdapter(native^, float32_classes, float32_probabilities)',
            '    var inner = SelfTrainingClassifier(reader^)',
            '    var adapter = NumericClassifierAdapter(inner^)',
        ], True),
        ('gaussian_float32', nb.GaussianNB(), [
            '    var adapter = GaussianNBAdapter(GaussianNB[IntListDomain, DType.float32]())',
        ], False),
        ('native_float32_matrix', nb.GaussianNB(), [
            '    var adapter = NumericClassifierAdapter(GaussianNB[IntListDomain, DType.float32]())',
        ], False),
        ('logistic_float32', LogisticRegression(), [
            '    var adapter = LogisticRegressionAdapter(LogisticRegression[DType.float32]())',
        ], False),
        ('native_float64', graph_classifier(), [
            '    var native = WideWeightClassifier(LabelPropagation[DType.float32](gamma=2.0), True)',
            '    var adapter = NumericClassifierAdapter(native^, wide_weight_classes)',
        ], False),
    )
    for suffix, classifier, adapter, nested in cases:
        name = f'self_training_threshold_precision_{suffix}'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, 'float32') + adapter
        lines += [
            '    var model = SelfTrainingClassifier(adapter^)',
            '    var cloned = model.__sklearn_clone__()',
            '    assert_true(not cloned.__sklearn_is_fitted__())',
        ]
        if nested:
            classifier = training.SelfTrainingClassifier(classifier)
        model = training.SelfTrainingClassifier(classifier)
        for threshold, selected in ((.49999999, suffix == 'native_float64'),
                                    (.49999995, True), (.5, False)):
            model.set_params(threshold=threshold).fit(X, y)
            assert (model.labeled_iter_[-1] == 1) == selected
            lines += [
                f'    _ = cloned.set_params(threshold={threshold}).fit(X, {ints(y)})',
                f'    assert_equal(cloned.classes_, {ints(model.classes_)})',
                f'    assert_equal(cloned.labeled_iter_, {ints(model.labeled_iter_)})',
                f'    assert_equal(cloned.n_iter_, {model.n_iter_})',
                f'    assert_equal(cloned.termination_condition_, "{model.termination_condition_}")',
            ]
            if selected:
                lines.append(f'    assert_equal(cloned.transduction_[4].value(), {model.transduction_[-1]})')
            else:
                lines.append('    assert_true(not cloned.transduction_[4])')
                lines += check_array('cloned.predict_proba(X)', model.predict_proba(X), 5e-6)
        yield name, '\n'.join(lines)


def float64_score_weight_case(training, graph, X, query, targets):
    X, query = X.astype(np.float32), query.astype(np.float32)
    model = training.SelfTrainingClassifier(graph.LabelPropagation(gamma=2.0)).fit(X, targets)
    truth = model.predict(query)
    truth[0] = 3 if truth[0] == 7 else 7
    weights = np.array([5., 1., 1., 1.], dtype=np.float32)
    weighted = model.estimator_.score(query, truth, sample_weight=weights.astype(np.float64))
    name = 'float32_features_with_float64_score_weights'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, 'float32') + array('query', query, 'float32')
    lines += [
        '    var graph = LabelPropagation[DType.float32](gamma=2.0)',
        '    _ = graph.set_score_request(sample_weight="validation_weights")',
        '    var native = WideWeightClassifier(graph^, True)',
        '    var base = NumericClassifierAdapter[WideWeightClassifier](native^, wide_weight_classes)',
        '    var model = SelfTrainingClassifier(base^)',
        f'    _ = model.fit(X, {ints(targets)})',
        f'    var truth = {ints(truth)}',
        f'    assert_equal(model.score(query, truth), {literal(model.score(query, truth))})',
        '    var padded = zeros[DType.float32](Shape(8))',
        '    for i in range(4):',
        '        padded.unsafe_set(2 * i + 1, Float32(5 if i == 0 else 1))',
        '    var weights = padded.view_with_layout(Shape(4), Strides(2), 1)',
        f'    assert_equal(model.score(query, truth, sample_weight=weights.view()), {literal(weighted)})',
        f'    assert_equal(model.score(query, truth, metadata={{"validation_weights": weights^}}), {literal(weighted)})',
    ]
    return name, '\n'.join(lines)


def nested_float32_probability_case(training, base, X, query, targets, refit_targets):
    from sklearn.utils.metaestimators import available_if

    class Float32ProbabilityBase(base):
        @available_if(lambda self: self.expose_probabilities and hasattr(self, 'model_'))
        def predict_proba(self, X):
            return super().predict_proba(X).astype(np.float32)

    X, query = X.astype(np.float32), query.astype(np.float32)
    inner = training.SelfTrainingClassifier(Float32ProbabilityBase(), max_iter=0)
    model = training.SelfTrainingClassifier(inner).fit(X, targets)
    assert not hasattr(model, 'predict')
    assert model.termination_condition_ == 'all_labeled'
    disabled_inner = training.SelfTrainingClassifier(
        Float32ProbabilityBase(expose_probabilities=False), max_iter=0,
    )
    disabled = training.SelfTrainingClassifier(disabled_inner)
    with np.testing.assert_raises(AttributeError):
        disabled.fit(X, targets)
    disabled.set_params(max_iter=0).fit(X, targets)
    assert not hasattr(disabled, 'predict_proba')
    name = 'nested_self_training_with_float32_probability_reader'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, 'float32') + array('query', query, 'float32')
    lines += [
        '    var estimator = Float32ProbabilityBase(LabelPropagation[DType.float32](gamma=2.0), True)',
        '    var base = Float32ProbabilityAdapter(',
        '        estimator^, float32_classes, float32_probabilities,',
        '        has_predict_proba=float32_available,',
        '    )',
        '    var inner = Float32ProbabilityTraining(base^, max_iter=0)',
        '    var nested = NumericClassifierAdapter(inner^)',
        '    var model = SelfTrainingClassifier(nested^)',
        '    comptime assert not conforms_to(type_of(model), Predictor)',
        '    assert_equal(model.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = model.predict_proba(query)',
        f'    _ = model.fit(X, {ints(targets)})',
        '    assert_true(model.has_predict_proba())',
        f'    assert_equal(model.get_classes(), {ints(model.classes_)})',
        f'    assert_equal(model.n_iter_, {model.n_iter_})',
        f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
        f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
        f'    var expected_labels = {ints(model.transduction_)}',
        '    for i in range(len(expected_labels)):',
        '        assert_equal(model.transduction_[i].value(), expected_labels[i])',
    ]
    # Account for Float32 graph arithmetic and response rounding.
    lines += check_array('model.predict_proba(query)', model.predict_proba(query), 1e-7)
    lines += [
        '    var cloned = model.__sklearn_clone__()',
        '    assert_equal(cloned.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.get_classes()',
        f'    _ = cloned.fit(X, {ints(refit_targets)})',
        f'    assert_equal(model.get_classes(), {ints(model.classes_)})',
    ]
    model.fit(X, refit_targets)
    lines += [f'    assert_equal(cloned.get_classes(), {ints(model.classes_)})']
    lines += check_array('cloned.predict_proba(query)', model.predict_proba(query), 1e-7)
    lines += [
        '    var disabled_base = Float32ProbabilityAdapter(',
        '        Float32ProbabilityBase(LabelPropagation[DType.float32](gamma=2.0), False),',
        '        float32_classes, float32_probabilities, has_predict_proba=float32_available,',
        '    )',
        '    var disabled_inner = Float32ProbabilityTraining(disabled_base^, max_iter=0)',
        '    var disabled = SelfTrainingClassifier(NumericClassifierAdapter(disabled_inner^))',
        '    with assert_raises(contains="fitted estimator does not expose predict_proba"):',
        f'        _ = disabled.fit(X, {ints(targets)})',
        f'    _ = disabled.set_params(max_iter=Optional(Optional(0))).fit(X, {ints(targets)})',
        f'    assert_equal(disabled.get_classes(), {ints(disabled.classes_)})',
        f'    assert_equal(disabled.labeled_iter_, {ints(disabled.labeled_iter_)})',
        f'    assert_equal(disabled.termination_condition_, "{disabled.termination_condition_}")',
        '    assert_equal(disabled.has_predict_proba(), False)',
    ]
    return name, '\n'.join(lines)


def probability_only_classifier_case(training, base, X, query, targets):
    fitted = training.SelfTrainingClassifier(base())
    assert not hasattr(fitted, 'predict_proba')
    fitted.fit(X, targets)
    assert hasattr(fitted, 'predict_proba')
    assert not hasattr(fitted, 'predict')
    assert not hasattr(fitted, 'score')
    assert fitted.termination_condition_ == 'all_labeled'
    disabled = training.SelfTrainingClassifier(base(expose_probabilities=False))
    with np.testing.assert_raises(AttributeError):
        disabled.fit(X, targets)
    disabled.set_params(max_iter=0).fit(X, targets)
    assert not hasattr(disabled, 'predict_proba')
    name = 'self_training_with_probability_only_classifier'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    lines += [
        '    var estimator = ProbabilityOnlyClassifier(LabelPropagation(gamma=2.0), True)',
        '    var base = NumericClassifierAdapter(',
        '        estimator^, probability_only_classes, probability_only_proba,',
        '        has_predict_proba=probability_only_available,',
        '    )',
        '    var model = SelfTrainingClassifier[type_of(base)](base^)',
        '    comptime assert not conforms_to(type_of(model), Predictor)',
        '    comptime assert not conforms_to(type_of(model), SupervisedScorer)',
        '    assert_equal(model.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = model.predict_proba(query)',
        f'    _ = model.fit(X, {ints(targets)})',
        '    assert_true(model.has_predict_proba())',
        f'    assert_equal(model.get_classes(), {ints(fitted.classes_)})',
        f'    assert_equal(model.n_iter_, {fitted.n_iter_})',
        f'    assert_equal(model.labeled_iter_, {ints(fitted.labeled_iter_)})',
        f'    assert_equal(model.termination_condition_, "{fitted.termination_condition_}")',
        f'    var expected_labels = {ints(fitted.transduction_)}',
        '    for i in range(len(expected_labels)):',
        '        assert_equal(model.transduction_[i].value(), expected_labels[i])',
    ]
    lines += check_array('model.predict_proba(query)', fitted.predict_proba(query), 2e-9)
    lines += [
        '    var cloned = model.__sklearn_clone__()',
        '    assert_equal(cloned.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.predict_proba(query)',
        f'    _ = cloned.fit(X, {ints(targets)})',
        '    assert_true(cloned.has_predict_proba())',
    ]
    lines += check_array('cloned.predict_proba(query)', fitted.predict_proba(query), 2e-9)
    lines += [
        '    var params = cloned.get_params()',
        '    params.estimator.value().estimator.expose_probabilities = False',
        '    _ = cloned.set_params(params)',
        '    assert_true(cloned.has_predict_proba())',
        '    with assert_raises(contains="fitted estimator does not expose predict_proba"):',
        f'        _ = cloned.fit(X, {ints(targets)})',
        '    assert_equal(cloned.__sklearn_is_fitted__(), False)',
        '    _ = cloned.set_params(max_iter=Optional(Optional(0)))',
        f'    _ = cloned.fit(X, {ints(targets)})',
        f'    assert_equal(cloned.get_classes(), {ints(disabled.classes_)})',
        f'    assert_equal(cloned.labeled_iter_, {ints(disabled.labeled_iter_)})',
        f'    assert_equal(cloned.termination_condition_, "{disabled.termination_condition_}")',
        '    assert_equal(cloned.has_predict_proba(), False)',
        '    with assert_raises(contains="fitted estimator does not expose predict_proba"):',
        '        _ = cloned.predict_proba(query)',
        '    assert_true(model.has_predict_proba())',
    ]
    return name, '\n'.join(lines)


def nested_unscored_classifier_case(training, base, X, query, targets):
    # The inner fit receives only labeled rows, so a zero iteration limit is enough.
    inner = training.SelfTrainingClassifier(base(), max_iter=0)
    model = make_pipeline(StandardScaler(), training.SelfTrainingClassifier(inner))
    model.fit(X, targets)
    assert not hasattr(model, 'score')
    fitted = model[-1]
    assert fitted.termination_condition_ == 'all_labeled'
    name = 'nested_self_training_without_score'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    lines += [
        '    var estimator = UnscoredClassifier(LabelPropagation(gamma=2.0), True)',
        '    var base = NumericClassifierAdapter(estimator^, unscored_classes)',
        '    var inner = UnscoredSelfTraining(base^, max_iter=0)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = inner.get_classes()',
        '    var nested = NumericClassifierAdapter(inner^)',
        '    var pipe = make_pipeline(StandardScaler(), SelfTrainingClassifier(nested^))',
        '    comptime assert conforms_to(type_of(pipe), ProbabilityPredictor)',
        '    comptime assert not conforms_to(type_of(pipe), SupervisedScorer)',
        f'    _ = pipe.fit(X, {ints(targets)})',
        f'    assert_equal(pipe.estimator.get_classes(), {ints(fitted.classes_)})',
        f'    assert_equal(pipe.estimator.n_iter_, {fitted.n_iter_})',
        f'    assert_equal(pipe.estimator.labeled_iter_, {ints(fitted.labeled_iter_)})',
        f'    assert_equal(pipe.estimator.termination_condition_, "{fitted.termination_condition_}")',
        f'    var expected_labels = {ints(fitted.transduction_)}',
        '    for i in range(len(expected_labels)):',
        '        assert_equal(pipe.estimator.transduction_[i].value(), expected_labels[i])',
        '    ref inner_fitted = pipe.estimator.estimator_.value().estimator',
        '    var classes = inner_fitted.get_classes()',
        '    classes[0] = 999',
        f'    assert_equal(inner_fitted.get_classes(), {ints(fitted.estimator_.classes_)})',
        f'    assert_equal(pipe.predict(query), {ints(model.predict(query))})',
    ]
    lines += check_array('pipe.predict_proba(query)', model.predict_proba(query), 2e-9)
    return name, '\n'.join(lines)


def nested_log_only_case(training, base, X, query, targets, *, can_predict=True,
                         independent_native_check=False):
    inner = training.SelfTrainingClassifier(base(), max_iter=0)
    model = training.SelfTrainingClassifier(inner, max_iter=0)
    assert not hasattr(model, 'predict_log_proba')
    model.fit(X, targets)
    assert hasattr(model, 'predict') == can_predict
    assert not hasattr(model, 'predict_proba')
    assert hasattr(model, 'predict_log_proba')
    assert not hasattr(sklearn.base.clone(model), 'predict_log_proba')
    name = 'nested_self_training_with_only_log_probabilities'
    if not can_predict:
        name += '_without_predict'
    if independent_native_check:
        name += '_with_independent_availability'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    if independent_native_check:
        lines += [
            '    var estimator = UnscoredClassifier(LabelPropagation(gamma=2.0), False)',
            '    var base = NumericClassifierAdapter(',
            '        estimator^, unscored_classes, has_predict_log_proba=unscored_log_proba_available,',
            '    )',
            '    var inner = UnscoredSelfTraining(base^, max_iter=0)',
        ]
    elif can_predict:
        lines += [
            '    var estimator = UnscoredClassifier(LabelPropagation(gamma=2.0), True)',
            '    var base = NumericClassifierAdapter(',
            '        estimator^, unscored_classes, unscored_proba,',
            '        has_predict_proba=unscored_proba_disabled,',
            '    )',
            '    var inner = UnscoredSelfTraining(base^, max_iter=0)',
        ]
    else:
        lines += [
            '    var base = LogOnlyAdapter(LabelPropagation(gamma=2.0))',
            '    var inner = SelfTrainingClassifier(base^, max_iter=0)',
        ]
    lines += [
        '    var nested = NumericClassifierAdapter(inner^)',
        '    var model = SelfTrainingClassifier(nested^, max_iter=0)',
        f'    comptime assert conforms_to(type_of(model), Predictor) == {can_predict}',
        f'    comptime assert conforms_to(type_of(model), LogProbabilityPredictor) == {can_predict}',
        '    assert_equal(model.has_predict_log_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = model.predict_log_proba(query)',
        f'    _ = model.fit(X, {ints(targets)})',
        '    assert_equal(model.has_predict_proba(), False)',
        '    assert_true(model.has_predict_log_proba())',
        '    with assert_raises(contains="fitted estimator does not expose predict_proba"):',
        '        _ = model.predict_proba(query)',
    ]
    lines += check_array('model.predict_log_proba(query)', model.predict_log_proba(query), 2e-9)
    lines += [
        '    var cloned = model.__sklearn_clone__()',
        '    assert_equal(cloned.has_predict_log_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.predict_log_proba(query)',
        f'    _ = cloned.fit(X, {ints(targets)})',
        '    assert_true(cloned.has_predict_log_proba())',
    ]
    lines += check_array('cloned.predict_log_proba(query)', model.predict_log_proba(query), 2e-9)
    return name, '\n'.join(lines)


def text_self_training_pipeline_case(training, logistic):
    from sklearn.feature_extraction import text

    # Use the pinned text implementation and the gallery's vocabulary settings
    # on a small local corpus that includes a row with no retained terms.
    if Path(text.__file__).read_bytes() != pinned_source(TEXT_SOURCE).read_bytes():
        raise RuntimeError(f'support wheel source drift: {TEXT_SOURCE}')
    pinned_source(NEWSGROUPS_GALLERY)
    documents = [
        f'forum {topic} {suffix}'.strip()
        for topic in ('graphics rendering', 'hardware storage', 'systems windows')
        for suffix in ('', 'details', 'update', 'request', 'response', 'discussion', 'guide', 'notes')
    ] + ['forum unknown']
    y = [label if i < 6 else -1 for label in (7, 2, 11) for i in range(8)] + [-1]
    query = [
        'graphics rendering details', 'storage hardware', 'windows systems',
        'systems rendering windows',
    ]
    truth = [7, 2, 11, 7]
    model = make_pipeline(
        text.CountVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.8),
        text.TfidfTransformer(),
        training.SelfTrainingClassifier(logistic(C=30., tol=1e-9)),
    ).fit(documents, y)
    fitted = model[-1]
    assert fitted.n_iter_ == 2 and fitted.termination_condition_ == 'no_change'
    assert np.array_equal(fitted.transduction_ < 0, np.arange(len(y)) == len(y) - 1)
    expected_proba = model.predict_proba(query)
    probability_tolerance = LOGISTIC_TOLERANCES['float64']['probability']
    refit_y = [23 if label == 11 else label for label in y]
    refit = sklearn.base.clone(model).fit(documents, refit_y)
    encoded_transduction = [
        'None' if label == -1 else f'Optional[Int]({label})'
        for label in fitted.transduction_
    ]
    terms = json.dumps(model[0].get_feature_names_out().tolist())

    name = 'dense_text_self_training_pipeline_logistic'
    lines = [
        f'@no_inline\ndef {name}() raises:',
        f'    var documents = List[String]({json.dumps(documents)})',
        f'    var query = List[String]({json.dumps(query)})',
        '    var count = CountVectorizer(ngram_range=(1, 2), min_df=5, max_df=Float64(0.8))',
        '    var tfidf = TfidfTransformer[DType.int64]()',
        '    var adapter = LogisticRegressionAdapter(LogisticRegression(C=30.0, tol=1e-9))',
        '    var model = SelfTrainingClassifier(adapter^)',
        '    var pipe = make_pipeline(count^, tfidf^, model^)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = pipe.predict(query)',
        f'    _ = pipe.fit(documents, {ints(y)})',
        '    ref fitted = pipe.estimator.estimator',
        f'    assert_equal(fitted.n_iter_, {fitted.n_iter_})',
        f'    assert_equal(fitted.termination_condition_, "{fitted.termination_condition_}")',
        f'    assert_equal(fitted.labeled_iter_, {ints(fitted.labeled_iter_)})',
        f'    assert_equal(fitted.transduction_, List[Optional[Int]]([{", ".join(encoded_transduction)}]))',
        f'    assert_equal(pipe.transformer.get_feature_names_out(), List[String]({terms}))',
        f'    assert_equal(pipe.get_classes(), {ints(model.classes_)})',
        f'    assert_equal(pipe.predict(query), {ints(model.predict(query))})',
        f'    assert_equal(pipe.score(query, {ints(truth)}), {literal(model.score(query, truth))})',
        '    var counts = pipe.transformer.transform(query)',
    ]
    expected_tfidf = model[1].transform(model[0].transform(query)).toarray()
    lines += check_array(
        'pipe.estimator.transformer.transform(counts)', expected_tfidf, TEXT_WEIGHT_TOLERANCE
    )
    lines += check_array('pipe.predict_proba(query)', expected_proba, probability_tolerance)
    lines += [
        '    var cloned = pipe.__sklearn_clone__()',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.get_classes()',
        f'    _ = cloned.fit(documents, {ints(refit_y)})',
        f'    assert_equal(cloned.get_classes(), {ints(refit.classes_)})',
        f'    assert_equal(cloned.predict(query), {ints(refit.predict(query))})',
        f'    _ = cloned.fit(documents, {ints(y)})',
        f'    assert_equal(cloned.get_classes(), {ints(model.classes_)})',
        f'    assert_equal(pipe.predict(query), {ints(model.predict(query))})',
    ]
    return name, '\n'.join(lines)


def check_fit_warnings(expected):
    lines = [f'    assert_equal(len(model.fit_warnings), {len(expected)})']
    for i, warning in enumerate(expected):
        lines.extend([
            f'    assert_equal(model.fit_warnings[{i}].category, {json.dumps(warning.category.__name__)})',
            f'    assert_equal(model.fit_warnings[{i}].message, {json.dumps(str(warning.message))})',
        ])
    return lines


def fully_labeled_warning_case(training, graph):
    X = np.array([[0.], [1.], [.9], [.1]])
    y = [0, 1, 1, 0]
    base = graph.LabelPropagation(gamma=2.)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        training.SelfTrainingClassifier(base, criterion='k_best', k_best=3).fit(X, y)

    name = 'fully_labeled_k_best_warnings'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X)
    lines += [
        '    var base = GraphClassifierAdapter(LabelPropagation(gamma=2.0))',
        '    var model = SelfTrainingClassifier[type_of(base)](base^, criterion="k_best", k_best=3)',
        f'    _ = model.fit(X, {ints(y)})',
    ]
    return name, '\n'.join(lines + check_fit_warnings(recorded))


def callable_graph_self_training_cases(training, graph):
    y = [7, 7, -1, -1, -1, -1, 3, 3]
    truth = [7, 7, 7, 7, 3, 3, 3, 3]

    def affinity(train, query):
        return np.exp(-6.0 * (train - query.T) ** 2)

    for dtype, tolerance in (('float64', 2e-9), ('float32', 3e-5)):
        X = np.array([[0.], [.03], [.08], [.34], [.67], [.93], [1.], [1.08]], dtype=dtype)
        Q = np.array([[.07], [.45], [.81]], dtype=dtype)
        for estimator in ('LabelPropagation', 'LabelSpreading'):
            base = getattr(graph, estimator)(kernel=affinity)
            model = training.SelfTrainingClassifier(base, threshold=.8).fit(X, y)
            assert np.any(model.labeled_iter_ > 0)
            name = f'callable_self_training_{estimator}_{dtype}'
            lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype) + array('Q', Q, dtype)
            lines += [
                f'    var graph = {estimator}[DType.{dtype}, CallableRBF[DType.{dtype}]]("callable", affinity=CallableRBF[DType.{dtype}](6.0))',
                '    var base = GraphClassifierAdapter(graph^)',
                '    var model = SelfTrainingClassifier(base^, threshold=.8)',
                f'    comptime assert type_of(model) == SelfTrainingClassifier[type_of(base), DType.{dtype}]',
                '    var cloned = model.__sklearn_clone__()',
                '    assert_true(not cloned.__sklearn_is_fitted__())',
                f'    _ = cloned.fit(X, {ints(y)})',
                f'    assert_equal(cloned.classes_, {ints(model.classes_)})',
                f'    assert_equal(cloned.labeled_iter_, {ints(model.labeled_iter_)})',
                f'    assert_equal(cloned.n_iter_, {model.n_iter_})',
                f'    assert_equal(cloned.termination_condition_, "{model.termination_condition_}")',
                f'    assert_equal(cloned.predict(Q), {ints(model.predict(Q))})',
                f'    assert_equal(cloned.score(X, {ints(truth)}), {literal(model.score(X, truth))})',
                f'    var expected = {ints(model.transduction_)}',
                '    for i in range(len(expected)):',
                '        assert_equal(cloned.transduction_[i].or_else(-1), expected[i])',
            ]
            lines += check_array('cloned.predict_proba(Q)', model.predict_proba(Q), tolerance)
            yield name, '\n'.join(lines)


def bernoulli_self_training_case(training, nb):
    name = 'numeric_adapter_bernoulli_class_reader'
    X = np.array([
        [0., 0., 1.], [1., 1., 0.], [0., 0., 1.], [1., 1., 0.],
        [0., 0., 1.], [1., 1., 0.], [0., 1., 0.], [1., 0., 1.],
    ])
    y = [7, -4, 7, -4, -1, -1, -1, -1]
    truth = [7, -4, 7, -4, 7, -4, -4, 7]
    model = training.SelfTrainingClassifier(nb.BernoulliNB(alpha=.75), threshold=.85)
    model.fit(X, y)
    assert model.labeled_iter_.tolist() == [0, 0, 0, 0, 1, 1, -1, -1]
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X)
    lines += [
        '    def read_classes(model: BernoulliNB[]) -> List[Int]:',
        '        return model.classes_.copy()',
        '    var base = NumericClassifierAdapter(BernoulliNB(alpha=.75), read_classes)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = base.classes()',
        '    var model = SelfTrainingClassifier[type_of(base)](base^, threshold=.85)',
        f'    _ = model.fit(X, {ints(y)})',
        '    assert_true(not model.estimator.value().estimator.__sklearn_is_fitted__())',
        f'    assert_equal(model.classes_, {ints(model.classes_)})',
        f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
        f'    assert_equal(model.n_iter_, {model.n_iter_})',
        f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
        f'    assert_equal(model.predict(X), {ints(model.predict(X))})',
        f'    assert_equal(model.score(X, {ints(truth)}), {literal(model.score(X, truth))})',
    ]
    for i, label in enumerate(model.transduction_):
        if label == -1:
            lines.append(f'    assert_true(not model.transduction_[{i}])')
        else:
            lines.append(f'    assert_equal(model.transduction_[{i}].value(), {label})')
    lines += check_array('model.predict_proba(X)', model.predict_proba(X),
                         BERNOULLI_PROBABILITY_TOLERANCE)
    lines += check_array('model.predict_log_proba(X)', model.predict_log_proba(X),
                         BERNOULLI_PROBABILITY_TOLERANCE)
    refit_y = [14 if label == 7 else label for label in y]
    model.fit(X, refit_y)
    lines += [
        '    var cloned = model.__sklearn_clone__()',
        '    assert_true(not cloned.__sklearn_is_fitted__())',
        f'    _ = cloned.fit(X, {ints(refit_y)})',
        f'    _ = model.fit(X, {ints(refit_y)})',
        f'    assert_equal(model.classes_, {ints(model.classes_)})',
        '    assert_equal(cloned.classes_, model.classes_)',
        f'    assert_equal(cloned.predict(X), {ints(model.predict(X))})',
        '    assert_equal(model.predict(X), cloned.predict(X))',
    ]
    return name, '\n'.join(lines)


def string_classifier_adapter_case(training, estimator, name, adapter, dtype, tolerance):
    # The last row is close to the decision boundary with confidence below .9.
    X = np.array([[0.], [.2], [2.], [2.2], [.1], [2.1], [1.102]], dtype=dtype)
    y = np.array(['z', 'z', '-1', '-1', -1, -1, -1], dtype=object)
    truth = ['z', 'z', '-1', '-1', 'z', '-1', 'z']
    model = training.SelfTrainingClassifier(estimator, threshold=.9).fit(X, y)
    assert model.labeled_iter_.tolist() == [0, 0, 0, 0, 1, 1, -1]

    def strings(values):
        return 'List[String]([' + ', '.join(json.dumps(v) for v in values) + '])'

    def tagged(values):
        return '[' + ', '.join(
            'None' if value == -1 else f'String({json.dumps(value)})'
            for value in values
        ) + ']'

    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype)
    lines += adapter + [
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = base.classes()',
        '    var model = SelfTrainingClassifier(base^, threshold=.9)',
        f'    var y: List[Optional[String]] = {tagged(y)}',
        '    _ = model.fit(X, y)',
        '    assert_true(not model.estimator.value().estimator.__sklearn_is_fitted__())',
        f'    assert_equal(model.classes_, {strings(model.classes_)})',
        f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
        f'    assert_equal(model.n_iter_, {model.n_iter_})',
        f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
        f'    assert_equal(model.predict(X), {strings(model.predict(X))})',
        f'    assert_equal(model.score(X, {strings(truth)}), {literal(model.score(X, truth))})',
        '    var classes = model.estimator_.value().classes()',
        '    classes[0] = "changed"',
        f'    assert_equal(model.estimator_.value().classes(), {strings(model.classes_)})',
    ]
    for i, label in enumerate(model.transduction_):
        if label == -1:
            lines.append(f'    assert_true(not model.transduction_[{i}])')
        else:
            lines.append(f'    assert_equal(model.transduction_[{i}].value(), {json.dumps(label)})')
    lines += check_array('model.predict_proba(X)', model.predict_proba(X), tolerance)
    lines += [
        '    var cloned = model.__sklearn_clone__()',
        '    assert_true(not cloned.__sklearn_is_fitted__())',
        '    var table = ColumnTable(X, ["distance"])',
        '    _ = cloned.fit(table, y)',
        '    assert_equal(cloned.feature_names_in_.value(), List[String](["distance"]))',
        '    assert_equal(cloned.classes_, model.classes_)',
        '    assert_equal(cloned.predict(table), model.predict(X))',
        f'    var truth: List[Optional[String]] = {tagged(truth)}',
        f'    assert_equal(cloned.score(table, truth), {literal(model.score(X, truth))})',
        f'    assert_equal(cloned.score(table, {strings(truth)}), {literal(model.score(X, truth))})',
    ]
    return name, '\n'.join(lines)


def k_best_boundary_case(training, graph):
    # One row ranks above the cutoff, four identical rows straddle it, and
    # one row ranks below it. Labeled rows are interleaved with candidates.
    X = np.array([[.25], [0.], [.25], [.25], [1.], [.25], [0.], [.5]])
    y = np.array([-1, 0, -1, -1, 1, -1, -1, -1])
    base = graph.LabelPropagation(gamma=2.)
    labeled = y != -1
    candidates = np.flatnonzero(~labeled)
    probabilities = base.fit(X[labeled], y[labeled]).predict_proba(X[candidates])
    confidence = probabilities.max(axis=1)
    assert confidence[4] > confidence[0] == confidence[1] == confidence[2] == confidence[3] > confidence[5]

    k_best = 3
    oracle = training.SelfTrainingClassifier(
        base, criterion='k_best', k_best=k_best, max_iter=1
    ).fit(X, y)
    selected = set(np.flatnonzero(oracle.labeled_iter_ == 1))
    assert len(selected) == k_best and 6 in selected and 7 not in selected

    # The oracle fixes the confidence boundary and count. Native selection
    # additionally promises the first original row among equal confidences.
    native_selected = np.argsort(-confidence, kind='stable')[:k_best]
    expected_iterations = np.where(labeled, 0, -1)
    expected_iterations[candidates[native_selected]] = 1
    expected_labels = y.copy()
    expected_labels[candidates[native_selected]] = base.classes_[
        probabilities[native_selected].argmax(axis=1)
    ]
    name = 'k_best_boundary_input_order'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X)
    lines += [
        '    var base = GraphClassifierAdapter(LabelPropagation(gamma=2.0))',
        f'    var model = SelfTrainingClassifier[type_of(base)](base^, criterion="k_best", k_best={k_best}, max_iter=1)',
        f'    _ = model.fit(X, {ints(y)})',
        f'    assert_equal(model.n_iter_, {oracle.n_iter_})',
        f'    assert_equal(model.termination_condition_, "{oracle.termination_condition_}")',
        f'    assert_equal(model.classes_, {ints(oracle.classes_)})',
        f'    assert_equal(model.labeled_iter_, {ints(expected_iterations)})',
    ]
    for i, label in enumerate(expected_labels):
        if label == -1:
            lines.append(f'    assert_true(not model.transduction_[{i}])')
        else:
            lines.append(f'    assert_equal(model.transduction_[{i}].value(), {label})')
    return name, '\n'.join(lines)


def nested_self_training_cases(training, graph):
    for dtype, string_labels, tolerance in (
        ('float64', False, 2e-9),
        ('float32', True, 3e-5),
    ):
        X = np.array([[0.], [.2], [2.], [2.2], [.1], [2.1]], dtype=dtype)
        if string_labels:
            y = np.array(['z', 'z', '-1', '-1', -1, -1], dtype=object)
            truth = ['-1', 'z', '-1', '-1', 'z', '-1']
        else:
            y = [7, 7, 3, 3, -1, -1]
            truth = [3, 7, 3, 3, 7, 3]
        inner = training.SelfTrainingClassifier(graph.LabelPropagation(gamma=2.0))
        pipeline = make_pipeline(StandardScaler(), inner)
        outer = training.SelfTrainingClassifier(pipeline, threshold=.9).fit(X, y)

        def native_labels(values):
            if not string_labels:
                return ints(values)
            entries = ', '.join(
                'Optional[String]()' if value == -1
                else f'Optional(String({json.dumps(value)}))'
                for value in values
            )
            return f'List[Optional[String]]([{entries}])'

        name = f'nested_self_training_pipeline_{dtype}'
        label_type = 'String' if string_labels else 'Int'
        adapter = 'ClassifierAdapter[type_of(pipeline), String]' if string_labels else 'NumericClassifierAdapter'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype)
        lines += [
            f'    var graph = LabelPropagation[DType.{dtype}, RBFAffinity[DType.{dtype}], {label_type}](gamma=2.0)',
            '    var inner = SelfTrainingClassifier(GraphClassifierAdapter(graph^))',
            f'    var scaler = StandardScaler[DType.{dtype}]()',
            '    var pipeline = make_pipeline(scaler^, inner^)',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = pipeline.get_classes()',
            f'    var model = SelfTrainingClassifier({adapter}(pipeline^), threshold=.9)',
            f'    _ = model.fit(X, {native_labels(y)})',
            f'    assert_equal(model.labeled_iter_, {ints(outer.labeled_iter_)})',
            f'    assert_equal(model.n_iter_, {outer.n_iter_})',
            f'    assert_equal(model.termination_condition_, "{outer.termination_condition_}")',
            '    ref fitted = model.estimator_.value().estimator',
            '    var classes = fitted.get_classes()',
            f'    assert_equal(len(classes), {len(outer.classes_)})',
        ]
        for index, label in enumerate(outer.classes_):
            actual = f'classes[{index}].value()' if string_labels else f'classes[{index}]'
            expected = json.dumps(label) if string_labels else str(label)
            lines.append(f'    assert_equal({actual}, {expected})')
        for index, label in enumerate(outer.transduction_):
            if label == -1:
                lines.append(f'    assert_true(not model.transduction_[{index}])')
            else:
                expected = json.dumps(label) if string_labels else str(label)
                lines.append(f'    assert_equal(model.transduction_[{index}].value(), {expected})')
        lines += [
            '    classes[0] = None' if string_labels else '    classes[0] = 999',
            '    assert_equal(fitted.get_classes()[0].value(), "-1")' if string_labels
            else '    assert_equal(fitted.get_classes()[0], 3)',
            '    var clone = model.__sklearn_clone__()',
            '    assert_true(not clone.__sklearn_is_fitted__())',
            f'    _ = clone.fit(X, {native_labels(y)})',
            '    assert_equal(clone.predict(X), model.predict(X))',
        ]
        expected = (
            'List[String]([' + ', '.join(json.dumps(value) for value in outer.predict(X)) + '])'
            if string_labels else ints(outer.predict(X))
        )
        lines += [
            f'    assert_equal(model.predict(X), {expected})',
            f'    assert_equal(model.score(X, {native_labels(truth)}), {literal(outer.score(X, truth))})',
        ]
        lines += check_array('model.predict_proba(X)', outer.predict_proba(X), tolerance)
        yield name, '\n'.join(lines)


def logistic_cases(training, logistic):
    rng = np.random.default_rng(LOGISTIC_SEED)
    for dtype, tolerances in LOGISTIC_TOLERANCES.items():
        proba_tol = tolerances['probability']
        decision_tol = tolerances['decision_or_log_probability']
        for n_classes in (2, 3):
            centers = [[-3., -1.], [3., -1.], [0., 4.]][:n_classes]
            X = np.concatenate([rng.normal(center, .9, (6, 2)) for center in centers]).astype(dtype)
            truth = np.repeat([35, -7, 12][:n_classes], 6)
            y = truth.copy()
            y.reshape(n_classes, 6)[:, 3:] = -1
            query = (X[1::2] + .2).astype(dtype)
            base = logistic(C=1.7, tol=1e-9, max_iter=500)
            model = training.SelfTrainingClassifier(base, threshold=.8)
            name = f'logistic_{dtype}_{n_classes}'
            lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype) + array('Q', query, dtype)
            lines += [
                f'    var base = NumericClassifierAdapter(LogisticRegression[DType.{dtype}](C=1.7, tol=1e-9, max_iter=500))',
                '    var model = SelfTrainingClassifier[type_of(base), integer_sentinel=True](base.copy(), threshold=.8)',
                '    with assert_raises():',
                '        _ = base.classes()',
                '    with assert_raises():',
                '        _ = model.predict_proba(Q)',
            ]
            for threshold, offset in ((.8, 0), (.95, 100)):
                targets = np.where(y == -1, -1, y + offset)
                model.set_params(threshold=threshold).fit(X, targets)
                lines += [
                    f'    _ = model.set_params(threshold={threshold}).fit(X, {ints(targets)})',
                    f'    assert_equal(model.classes_, {ints(model.classes_)})',
                    f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
                    f'    assert_equal(model.n_iter_, {model.n_iter_})',
                    f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
                ]
                for i, label in enumerate(model.transduction_):
                    lines.append(f'    assert_equal(model.transduction_[{i}].value(), {label})'
                                 if label != -1 else f'    assert_true(not model.transduction_[{i}])')
                lines += check_array('model.predict_proba(Q)', model.predict_proba(query), proba_tol)
                lines += check_array('model.predict_log_proba(Q)', model.predict_log_proba(query), decision_tol)
                decision = model.decision_function(query)
                lines += [f'    assert_equal(model.decision_function(Q).ndim, {decision.ndim})']
                decision = decision.reshape(len(query), -1)
                lines += check_array(
                    f'model.decision_function(Q).reshape(Shape({len(query)}, {decision.shape[1]}))',
                    decision, decision_tol)
                lines += [f'    assert_equal(model.predict(Q), {ints(model.predict(query))})',
                          f'    assert_equal(model.score(X, {ints(truth + offset)}), {literal(model.score(X, truth + offset))})']
            invalid = np.where(y == -1, -1, y[0])
            try:
                model.fit(X, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("sklearn accepted one labeled class for logistic regression")
            lines += [
                '    assert_true(not base.estimator.__sklearn_is_fitted__())',
                '    var cloned = model.__sklearn_clone__()',
                '    assert_true(not cloned.__sklearn_is_fitted__())',
                '    assert_equal(cloned.estimator.value().estimator.C, 1.7)',
                '    assert_equal(cloned.threshold, .95)',
                '    with assert_raises():',
                f'        _ = model.fit(X, {ints(invalid)})',
                '    with assert_raises():',
                '        _ = model.predict(Q)',
            ]
            yield name, '\n'.join(lines)


def named_input_cases(training, logistic, pandas):
    names = ['length', 'width']
    y = [7, 7, 3, 3, -1, -1]
    truth = [7, 7, 3, 3, 7, 3]
    for dtype, tolerances in LOGISTIC_TOLERANCES.items():
        X = np.array([[-3, 0], [-2, 1], [3, 0], [2, -1], [-2, .5], [2, -.5]], dtype=dtype)
        table = pandas.DataFrame(X, columns=names)
        oracle = training.SelfTrainingClassifier(logistic(tol=1e-9), threshold=.75)
        oracle.fit(table, y)
        assert oracle.feature_names_in_.tolist() == names
        assert not hasattr(oracle.estimator_, 'feature_names_in_')
        for invalid in (table[names[::-1]], table.rename(columns={'width': 'depth'})):
            for method in ('predict', 'predict_proba', 'predict_log_proba', 'decision_function', 'score'):
                args = (invalid, truth) if method == 'score' else (invalid,)
                try:
                    getattr(oracle, method)(*args)
                except ValueError as error:
                    assert 'feature names' in str(error)
                else:
                    raise AssertionError(f'Sklearn {method} accepted invalid feature names')

        name = f'named_self_training_{dtype}'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype)
        lines += [
            '    var names = List[String](["length", "width"])',
            '    var table = ColumnTable(X, names)',
            f'    var base = NumericClassifierAdapter(LogisticRegression[DType.{dtype}](tol=1e-9))',
            '    var model = SelfTrainingClassifier[type_of(base), integer_sentinel=True](base^)',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = model.predict(table)',
            f'    _ = model.fit(table, {ints(y)})',
            '    assert_equal(model.feature_names_in_.value(), names)',
            f'    assert_equal(model.n_features_in_, {oracle.n_features_in_})',
            f'    assert_equal(model.classes_, {ints(oracle.classes_)})',
            f'    assert_equal(model.labeled_iter_, {ints(oracle.labeled_iter_)})',
            f'    assert_equal(model.n_iter_, {oracle.n_iter_})',
            f'    assert_equal(model.termination_condition_, "{oracle.termination_condition_}")',
            f'    var transduction = {ints(oracle.transduction_)}',
            '    for i in range(len(transduction)):',
            '        assert_equal(model.transduction_[i].value(), transduction[i])',
            f'    assert_equal(model.predict(table), {ints(oracle.predict(table))})',
            f'    assert_equal(model.score(table, {ints(truth)}), {literal(oracle.score(table, truth))})',
        ]
        lines += check_array('model.predict_proba(table)', oracle.predict_proba(table),
                             tolerances['probability'])
        lines += check_array('model.predict_log_proba(table)', oracle.predict_log_proba(table),
                             tolerances['decision_or_log_probability'])
        lines += check_array('model.decision_function(table).reshape(Shape(6, 1))',
                             oracle.decision_function(table).reshape(6, 1),
                             tolerances['decision_or_log_probability'])
        lines += [
            '    var reordered = ColumnTable(X, ["width", "length"])',
            '    var renamed = ColumnTable(X, ["length", "depth"])',
            '    var tagged: List[Optional[Int]] = [7, 7, 3, 3, None, None]',
            '    var cloned = model.__sklearn_clone__()',
            '    assert_true(not cloned.feature_names_in_)',
            '    assert_equal(model.predict(X), model.predict(table))',
            f'    for invalid in List[ColumnTable[DType.{dtype}]]([reordered^, renamed.copy()]):',
        ]
        for method in ('predict', 'predict_proba', 'predict_log_proba', 'decision_function', 'score'):
            args = f'invalid, {ints(truth)}' if method == 'score' else 'invalid'
            lines += ['        with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):',
                      f'            _ = model.{method}({args})']
        lines += [
            '    var mixed = table.copy()',
            '    mixed.add_strings("text", ["a", "a", "b", "b", "a", "b"])',
            '    with assert_raises(contains="requires numeric storage"):',
            '        _ = model.fit(mixed, tagged)',
            '    assert_equal(model.feature_names_in_.value(), names)',
            '    assert_equal(model.predict(table), model.predict(X))',
            '    _ = model.fit(renamed, tagged)',
            '    assert_equal(model.feature_names_in_.value(), List[String](["length", "depth"]))',
            f'    _ = model.fit(X, {ints(y)})',
            '    assert_true(not model.feature_names_in_)',
            '    assert_equal(model.predict(table), model.predict(X))',
            '    var first = zeros[DType.int64](Shape(6))',
            f'    var second = zeros[DType.{dtype}](Shape(6, 1))',
            '    for row in range(6):',
            '        first.unsafe_set(row, X.unsafe_get(2 * row).cast[DType.int64]())',
            '        second.unsafe_set(row, X.unsafe_get(2 * row + 1))',
            '    var mixed_numeric = ColumnTable(second, ["width"])',
            '    mixed_numeric.add_numeric("length", first, position=0)',
            '    _ = model.fit(mixed_numeric, tagged)',
            '    assert_equal(model.feature_names_in_.value(), names)',
            '    assert_equal(model.predict(mixed_numeric), model.predict(table))',
        ]
        mixed_table = table.astype({'length': 'int64'})
        oracle.fit(mixed_table, y)
        lines += check_array('model.predict_proba(mixed_numeric)', oracle.predict_proba(mixed_table),
                             tolerances['probability'])
        oracle.fit(X, y)
        assert not hasattr(oracle, 'feature_names_in_')
        yield name, '\n'.join(lines)


def named_graph_cases(graph, pandas):
    names = ['length', 'width']
    y = [7, 7, 3, 3, -1, -1]
    truth = [7, 7, 3, 3, 7, 7]
    weights = [1., 2., 3., 4., 5., 6.]
    for dtype, tolerance in (('float32', '3e-5'), ('float64', '2e-9')):
        X = np.array([[-3, 0], [-2, 1], [3, 0], [2, -1], [-2, .5], [2, -.5]], dtype=dtype)
        table = pandas.DataFrame(X, columns=names).astype({'length': 'int64'})
        for estimator in ('LabelPropagation', 'LabelSpreading'):
            oracle = getattr(graph, estimator)(gamma=.7).fit(table, y)
            assert oracle.feature_names_in_.tolist() == names
            reordered = table[names[::-1]]
            renamed = table.rename(columns={'width': 'depth'})
            for invalid in (reordered, renamed):
                for method, args in (('predict', ()), ('predict_proba', ()), ('score', (truth,))):
                    with np.testing.assert_raises_regex(ValueError, 'feature names'):
                        getattr(oracle, method)(invalid, *args)

            name = f'named_{estimator.lower()}_{dtype}'
            lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype)
            lines += array('second', X[:, 1:], dtype)
            lines += [
                '    var names = List[String](["length", "width"])',
                '    var first = zeros[DType.int64](Shape(6))',
                '    for row in range(6):',
                '        first.unsafe_set(row, X.unsafe_get(2 * row).cast[DType.int64]())',
                '    var table = ColumnTable(second, ["width"])',
                '    table.add_numeric("length", first, position=0)',
                f'    var model = {estimator}[DType.{dtype}](gamma=.7)',
                '    with assert_raises(contains="NotFittedError"):',
                '        _ = model.predict(table)',
                f'    _ = model.fit(table, {ints(y)})',
                '    assert_equal(model.feature_names_in_.value(), names)',
                f'    assert_equal(model.n_features_in_, {oracle.n_features_in_})',
                f'    assert_equal(model.n_iter_, {oracle.n_iter_})',
                f'    assert_equal(model.classes_, {ints(oracle.classes_)})',
                f'    assert_equal(model.transduction_, {ints(oracle.transduction_)})',
                f'    assert_equal(model.predict(table), {ints(oracle.predict(table))})',
                f'    var weights = List[Float64]({weights})',
                f'    assert_equal(model.score(table, {ints(truth)}, weights^), '
                f'{literal(oracle.score(table, truth, sample_weight=weights))})',
            ]
            lines += check_array('model.label_distributions_', oracle.label_distributions_, tolerance)
            lines += check_array('model.predict_proba(table)', oracle.predict_proba(table), tolerance)
            lines += [
                '    var cloned = model.__sklearn_clone__()',
                '    assert_true(not cloned.feature_names_in_)',
                '    assert_true(not cloned.__sklearn_is_fitted__())',
                '    assert_equal(model.predict(X), model.predict(table))',
                '    var reordered = ColumnTable(X, ["width", "length"])',
                '    var renamed = ColumnTable(X, ["length", "depth"])',
                f'    for invalid in List[ColumnTable[DType.{dtype}]]([reordered^, renamed.copy()]):',
                '        with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):',
                '            _ = model.predict(invalid)',
                '        with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):',
                '            _ = model.predict_proba(invalid)',
                '        with assert_raises(contains="ValueError: The feature names should match those that were passed during fit."):',
                f'            _ = model.score(invalid, {ints(truth)})',
                '    var tagged: List[Optional[Int]] = [7, 7, 3, 3, None, None]',
                '    var mixed = table.copy()',
                '    mixed.add_strings("text", ["a", "a", "b", "b", "a", "b"])',
                '    with assert_raises(contains="requires numeric storage"):',
                '        _ = model.fit(mixed, tagged)',
                '    assert_equal(model.feature_names_in_.value(), names)',
                '    assert_equal(model.predict(table), model.predict(X))',
                '    _ = model.fit(renamed, tagged)',
                '    assert_equal(model.feature_names_in_.value(), List[String](["length", "depth"]))',
                f'    _ = model.fit(X, {ints(y)})',
                '    assert_true(not model.feature_names_in_)',
                '    assert_equal(model.predict(table), model.predict(X))',
            ]
            oracle.fit(renamed, y)
            assert oracle.feature_names_in_.tolist() == ['length', 'depth']
            oracle.fit(X, y)
            assert not hasattr(oracle, 'feature_names_in_')
            yield name, '\n'.join(lines)


def iris_self_training_case(training, estimator, adapter, name, probability_tolerance=None):
    iris = np.loadtxt(pinned_source(IRIS_DATA), delimiter=',', skiprows=1)
    X = iris[:, :-1]
    truth = iris[:, -1].astype(int)
    targets = truth.copy()
    targets[np.random.RandomState(RELEASE_HIGHLIGHT_SEED).rand(len(truth)) < .3] = -1
    model = training.SelfTrainingClassifier(estimator).fit(X, targets)
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X)
    lines += [
        f'    var base = {adapter}',
        '    var model = SelfTrainingClassifier[type_of(base)](base^)',
        f'    _ = model.fit(X, {ints(targets)})',
        f'    assert_equal(model.classes_, {ints(model.classes_)})',
        f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
        f'    assert_equal(model.n_iter_, {model.n_iter_})',
        f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
        f'    assert_equal(model.predict(X), {ints(model.predict(X))})',
        f'    var expected = {ints(model.transduction_)}',
        '    for i in range(len(expected)):',
        '        if expected[i] == -1:',
        '            assert_true(not model.transduction_[i])',
        '        else:',
        '            assert_equal(model.transduction_[i].value(), expected[i])',
    ]
    if probability_tolerance is not None:
        lines += check_array('model.predict_proba(X)', model.predict_proba(X), probability_tolerance)
        lines += [f'    assert_equal(model.score(X, {ints(truth)}), {literal(model.score(X, truth))})']
    return name, '\n'.join(lines)


def svc_reference():
    from sklearn.svm import SVC

    wheel = Path(sklearn.__file__).parent
    paths = [REFERENCE / 'sklearn/svm' / name
             for name in ('_base.py', '_classes.py', '_libsvm.pyx', '_libsvm.pxi')]
    for folder in ('libsvm', 'newrand'):
        paths.extend(sorted((REFERENCE / 'sklearn/svm/src' / folder).glob('*')))
    hashes = {}
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(REFERENCE)
        committed = subprocess.check_output(
            ['git', '-C', str(REFERENCE), 'show', f'{REVISION}:{relative}'])
        installed = wheel / relative.relative_to('sklearn')
        if committed != path.read_bytes() or committed != installed.read_bytes():
            raise RuntimeError(f'SVC oracle source mismatch: {relative}')
        hashes[str(relative)] = hashlib.sha256(committed).hexdigest()
    return SVC, hashes


def svc_score_weights_case(model, X, dtype):
    # Flip one known prediction so the weights change the measured accuracy.
    labels = model.predict(X).copy()
    labels[-1] = next(label for label in model.classes_ if label != labels[-1])
    weights = np.arange(1, len(labels) + 1, dtype=dtype)
    with sklearn.config_context(enable_metadata_routing=True):
        model.estimator.set_score_request(sample_weight='validation_weights')
        weighted = model.score(X, labels, validation_weights=weights)
        assert weighted != model.score(X, labels)
        with np.testing.assert_raises(ValueError):
            model.score(X, labels, validation_weights=weights[:, None])
        with np.testing.assert_raises(ValueError):
            model.score(X, labels, validation_weights=weights[:0])
    return array('weights_buffer', np.column_stack((np.full_like(weights, -99), weights)), dtype) + [
        f'    var weights = weights_buffer.view_with_layout(Shape({len(labels)}), NDArrayStrides(2), 1)',
        f'    var labels = {ints(labels)}',
        '    with assert_raises(contains="UnsetMetadataPassedError"):',
        '        _ = model.score(X, labels, metadata={"sample_weight": weights.view()})',
        f'    assert_equal(model.score(X, labels, sample_weight=weights.view()), {literal(weighted)})',
        '    with assert_raises(contains="ValueError"):',
        '        _ = model.score(X, labels, sample_weight=weights_buffer.view())',
        '    var empty = weights_buffer.view_with_layout(Shape(0), NDArrayStrides(2), 1)',
        '    with assert_raises(contains="ValueError"):',
        '        _ = model.score(X, labels, sample_weight=empty^)',
        '    _ = model.estimator.value().estimator.set_score_request(sample_weight="validation_weights")',
        f'    assert_equal(model.score(X, labels, metadata={{"validation_weights": weights.view()}}), {literal(weighted)})',
    ]


def calibrated_svc_cases(training, calibration, svc):
    rng = np.random.default_rng(CALIBRATED_SVC_SEED)
    for n_classes in (2, 3):
        centers = [[-3., -1.], [3., -1.], [0., 4.]][:n_classes]
        X = np.concatenate([rng.normal(center, .7, (10, 2)) for center in centers])
        truth = np.repeat([35, -7, 12][:n_classes], 10)
        y = truth.copy()
        y.reshape(n_classes, 10)[:, 6:] = -1
        query = X[1::2] + .25
        name = f'calibrated_svc_{n_classes}'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('Q', query)
        lines += [
            '    var svc = SVC(gamma=.5, random_state=42, tol=1e-7)',
            '    var calibrated = CalibratedClassifierCV(adapt_classifier(svc^), cv=5)',
            '    var base = CalibratedClassifierAdapter(calibrated^)',
            '    var model = SelfTrainingClassifier[type_of(base)](base.copy(), threshold=.60)',
            '    with assert_raises():',
            '        _ = base.classes()',
            '    with assert_raises():',
            '        _ = model.predict_proba(Q)',
        ]
        oracle_svc = svc(gamma=.5, random_state=42, tol=1e-7)
        model = training.SelfTrainingClassifier(
            calibration.CalibratedClassifierCV(oracle_svc, cv=5), threshold=.60)
        for threshold, offset in ((.60, 0), (.88, 100)):
            targets = np.where(y == -1, -1, y + offset)
            model.set_params(threshold=threshold).fit(X, targets)
            if not offset:
                assert (model.labeled_iter_ > 0).any()
            lines += [
                f'    _ = model.set_params(threshold={threshold}).fit(X, {ints(targets)})',
                f'    assert_equal(model.classes_, {ints(model.classes_)})',
                f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
                f'    assert_equal(model.n_iter_, {model.n_iter_})',
                f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
            ]
            for i, label in enumerate(model.transduction_):
                lines.append(f'    assert_equal(model.transduction_[{i}].value(), {label})'
                             if label != -1 else f'    assert_true(not model.transduction_[{i}])')
            lines += check_array('model.predict_proba(Q)', model.predict_proba(query), CALIBRATED_SVC_TOLERANCE)
            lines += [
                f'    assert_equal(model.predict(Q), {ints(model.predict(query))})',
                f'    assert_equal(model.score(X, {ints(truth + offset)}), {literal(model.score(X, truth + offset))})',
            ]
        lines += svc_score_weights_case(model, X, 'float64')
        lines += [
            '    var cloned = model.__sklearn_clone__()',
            '    assert_true(not cloned.__sklearn_is_fitted__())',
            '    assert_true(not base.estimator.__sklearn_is_fitted__())',
            '    assert_equal(cloned.threshold, .88)',
            '    assert_equal(cloned.get_metadata_routing().score.requested_name().value(), "validation_weights")',
            '    assert_equal(cloned.estimator.value().estimator.estimator.estimator().random_state, 42)',
            '    var overflowing_labels = List[Int](length=X.shape[0], fill=9007199254740993)',
            '    with assert_raises():',
            '        _ = model.fit(X, overflowing_labels)',
            '    with assert_raises():',
            '        _ = model.predict(Q)',
        ]
        yield name, '\n'.join(lines)


def calibrated_numeric_pipeline_cases(training, calibration, nb, *, svc=None):
    rng = np.random.default_rng(CALIBRATED_NUMERIC_SEED)
    centers = [[-3., -1.], [3., -1.], [0., 4.]]
    X = np.concatenate([rng.normal(center, .7, (10, 2)) for center in centers])
    truth = np.repeat([35, -7, 12], 10)
    y = truth.copy()
    y.reshape(3, 10)[:, 6:] = -1
    query = X[1::2] + .25
    scoring_labels = np.roll(truth, 1)
    weights = np.arange(1., len(truth) + 1.)

    for dtype, scalar in (('float32', 'Float32'), ('float64', 'Float64')):
        def labels(values, *, tagged=False, offset=0):
            # Keep the oracle's class order while using -1 as a real native label.
            entries = []
            for value in values:
                if tagged and value == -1:
                    entries.append(f'Optional[{scalar}]()')
                    continue
                entry = f'{scalar}({(-1 if value == 12 else value) + offset})'
                entries.append(f'Optional({entry})' if tagged else entry)
            return '[' + ', '.join(entries) + ']'

        if svc is None:
            name = f'calibrated_numeric_pipeline_{dtype}'
            estimator = nb.GaussianNB()
            native = f'GaussianNB[NumericDomain[DType.{dtype}]]()'
        else:
            name = f'calibrated_numeric_list_pipeline_{dtype}'
            estimator = svc(gamma=.5, random_state=42, tol=1e-8)
            native = f'SVC[{scalar}](gamma=.5, random_state=42, tol=1e-8)'
        model = training.SelfTrainingClassifier(calibration.CalibratedClassifierCV(estimator, cv=3))
        pipeline = make_pipeline(StandardScaler(), model)
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('Q', query)
        lines += array('weight_buffer', np.column_stack((np.full_like(weights, -99), weights)))
        lines += [
            f'    var weights = weight_buffer.view_with_layout(Shape({len(weights)}), NDArrayStrides(2), 1)',
            f'    var classifier = {native}',
            f'    var calibrated = CalibratedNumericClassifierCV[label_dtype=DType.{dtype}](classifier^, cv=3)',
            '    _ = calibrated.set_score_request(sample_weight="validation_weights")',
            f'    var base: ClassifierAdapter[type_of(calibrated), {scalar}] = adapt_floating_classifier(calibrated^)',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = base.classes()',
            '    var model_native = SelfTrainingClassifier(base^)',
            '    var pipe = make_pipeline(StandardScaler(), model_native^)',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = pipe.predict(Q)',
        ]
        for threshold, offset in ((.50, 0), (.99, 100)):
            model.set_params(threshold=threshold)
            pipeline.fit(X, y)
            assert (model.labeled_iter_ > 0).any() == (offset == 0)
            lines += [
                f'    var y_{offset}: List[Optional[{scalar}]] = {labels(y, tagged=True, offset=offset)}',
                f'    _ = pipe.estimator.set_params(threshold={threshold})',
                f'    _ = pipe.fit(X, y_{offset})',
                f'    assert_equal(pipe.estimator.classes_, List[{scalar}]({labels(model.classes_, offset=offset)}))',
                f'    assert_equal(pipe.get_classes(), List[Optional[{scalar}]]({labels(model.classes_, tagged=True, offset=offset)}))',
                f'    assert_equal(pipe.estimator.transduction_, List[Optional[{scalar}]]({labels(model.transduction_, tagged=True, offset=offset)}))',
                f'    assert_equal(pipe.estimator.labeled_iter_, {ints(model.labeled_iter_)})',
                f'    assert_equal(pipe.estimator.n_iter_, {model.n_iter_})',
                f'    assert_equal(pipe.estimator.termination_condition_, "{model.termination_condition_}")',
                f'    assert_equal(pipe.predict(Q), List[{scalar}]({labels(pipeline.predict(query), offset=offset)}))',
                f'    var truth_{offset}: List[Optional[{scalar}]] = {labels(scoring_labels, tagged=True, offset=offset)}',
                f'    assert_equal(pipe.score(X, truth_{offset}), {literal(pipeline.score(X, scoring_labels))})',
            ]
            lines += check_array(
                'pipe.predict_proba(Q)', pipeline.predict_proba(query), CALIBRATED_NUMERIC_TOLERANCE)
        with sklearn.config_context(enable_metadata_routing=True):
            model.estimator.set_score_request(sample_weight='validation_weights')
            weighted = model.score(
                pipeline[0].transform(X), scoring_labels, validation_weights=weights)
            assert weighted != model.score(pipeline[0].transform(X), scoring_labels)
        lines += [
            f'    assert_equal(pipe.score(X, truth_100, sample_weight=weights.view()), {literal(weighted)})',
            '    var clone = pipe.__sklearn_clone__()',
            '    assert_true(not clone.estimator.__sklearn_is_fitted__())',
            '    assert_equal(clone.estimator.threshold, .99)',
            '    _ = clone.fit(X, y_100)',
            '    assert_equal(clone.predict(Q), pipe.predict(Q))',
            f'    assert_equal(clone.score(X, truth_100, metadata={{"validation_weights": weights.view()}}), {literal(weighted)})',
            '    var missing = truth_100.copy()',
            '    missing[0] = None',
            '    with assert_raises(contains="requires a label for every row"):',
            '        _ = pipe.score(X, missing)',
            f'    var invalid = List[Optional[{scalar}]]()',
            '    with assert_raises(',
            f'        contains="ValueError: Found input variables with inconsistent numbers of samples: [{len(X)}, 0]"',
            '    ):',
            '        _ = pipe.estimator.fit(X, invalid)',
        ]
        yield name, '\n'.join(lines)


CALLABLE_SVC_PREAMBLE = '''
from moxie.semi_supervised import CallableSVCAdapter
from moxie.svm._contracts import Dense, KernelProvider

@fieldwise_init
struct AffineKernel(KernelProvider, Copyable):
    var offset: Float64

    def evaluate(self, x: Dense, train: Dense) raises -> Dense:
        return (x @ train.T()) + self.offset
'''


def affine_kernel(x, train):
    return x @ train.T + 0.5


def svc_probability_availability_cases(training, svc):
    X = np.array([[-3., -1.], [-2., -1.], [-1., -2.], [1., 2.], [2., 1.], [3., 1.]])
    labels = np.array([3, 3, 3, 7, 7, 7])
    for adapter, kernel in (
        ('SVCAdapter', 'rbf'),
        ('NumericClassifierAdapter', 'rbf'),
        ('CallableSVCAdapter', affine_kernel),
    ):
        def reference_svc(probability):
            return svc(kernel=kernel, gamma=.5, probability=probability, random_state=42)

        def native_svc(probability):
            kernel_arg = 'kernel="callable", ' if callable(kernel) else ''
            base = f'SVC[Int]({kernel_arg}gamma=.5, probability={probability}, random_state=42)'
            provider = ', AffineKernel(0.5)' if callable(kernel) else ''
            return f'{adapter}({base}{provider})'

        self_training = training.SelfTrainingClassifier(reference_svc(True), max_iter=0)
        pipe = make_pipeline(StandardScaler(), self_training)
        assert hasattr(pipe, 'predict_proba')
        assert hasattr(pipe, 'predict_log_proba')
        fitted_probabilities = pipe.fit(X, labels).predict_proba(X)
        fitted_log_probabilities = pipe.predict_log_proba(X)
        self_training.set_params(estimator=reference_svc(False))
        assert hasattr(pipe, 'predict_proba')
        assert hasattr(pipe, 'predict_log_proba')
        assert not hasattr(sklearn.base.clone(pipe), 'predict_proba')
        assert not hasattr(sklearn.base.clone(pipe), 'predict_log_proba')
        pipe.fit(X, labels)
        assert not hasattr(pipe, 'predict_proba')
        assert not hasattr(pipe, 'predict_log_proba')

        name = f'svc_probability_availability_{adapter.lower()}'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X)
        lines += [
            f'    var enabled = {native_svc("True")}',
            '    comptime Model = SelfTrainingClassifier[type_of(enabled), integer_sentinel=True]',
            '    var missing = Model()',
            '    assert_equal(missing.has_predict_proba(), False)',
            '    assert_equal(missing.has_predict_log_proba(), False)',
            '    var model = Model(enabled^, max_iter=0)',
            '    var pipe = make_pipeline(StandardScaler(), model^)',
            '    assert_true(pipe.has_predict_proba())',
            '    assert_true(pipe.estimator.has_predict_log_proba())',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = pipe.predict_proba(X)',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = pipe.predict_log_proba(X)',
            f'    var labels = {ints(labels)}',
            '    _ = pipe.fit(X, labels)',
            f'    var disabled = {native_svc("False")}',
            '    var params = pipe.estimator.get_params()',
            '    params.estimator = disabled^',
            '    _ = pipe.estimator.set_params(params)',
            '    assert_true(pipe.has_predict_proba())',
            '    assert_true(pipe.estimator.has_predict_log_proba())',
            '    var cloned = pipe.__sklearn_clone__()',
            '    assert_equal(cloned.has_predict_proba(), False)',
            '    assert_equal(cloned.estimator.has_predict_log_proba(), False)',
        ]
        lines += check_array('pipe.predict_proba(X)', fitted_probabilities, DIRECT_SVC_TOLERANCE)
        lines += check_array('pipe.predict_log_proba(X)', fitted_log_probabilities, DIRECT_SVC_TOLERANCE)
        lines += [
            '    _ = pipe.fit(X, labels)',
            '    assert_equal(pipe.has_predict_proba(), False)',
            '    assert_equal(pipe.estimator.has_predict_log_proba(), False)',
            '    with assert_raises(contains="fitted estimator does not expose predict_proba"):',
            '        _ = pipe.predict_proba(X)',
            '    with assert_raises(contains="fitted estimator does not expose predict_log_proba"):',
            '        _ = pipe.predict_log_proba(X)',
        ]
        yield name, '\n'.join(lines)


def direct_svc_cases(training, svc, *, callable_kernel=False):
    rng = np.random.default_rng(DIRECT_SVC_SEED)
    for n_classes in (2, 3):
        centers = [[-3., -1.], [3., -1.], [0., 4.]][:n_classes]
        features = np.concatenate([rng.normal(center, .7, (12, 2)) for center in centers])
        truth = np.repeat([35, -7, 12][:n_classes], 12)
        y = truth.copy()
        y.reshape(n_classes, 12)[:, 8:] = -1
        for dtype in ('float64', 'float32'):
            X = features.astype(dtype)
            query = (features[1::3] + .25).astype(dtype)
            kind = 'callable' if callable_kernel else 'direct'
            name = f'{kind}_svc_{n_classes}_{dtype}'
            lines = [f'@no_inline\ndef {name}() raises:']
            lines += array('X', X, dtype) + array('Q', query, dtype)
            if callable_kernel:
                adapter = (
                    'CallableSVCAdapter[Int, AffineKernel, DType.float32]'
                    if dtype == 'float32' else 'CallableSVCAdapter'
                )
                lines += [
                    '    var svc = SVC[Int](kernel="callable", probability=True, random_state=42, tol=1e-8)',
                    '    var provider = AffineKernel(0.5)',
                    f'    var base = {adapter}(svc^, provider^)',
                ]
            else:
                lines += [
                    '    var svc = SVC[Int](gamma=.5, probability=True, random_state=42, tol=1e-8)',
                    f'    var base = SVCAdapter[Int, DType.{dtype}](svc^)',
                ]
            lines += [
                '    var model = SelfTrainingClassifier(base.copy())',
                '    with assert_raises():',
                '        _ = base.classes()',
                '    with assert_raises():',
                '        _ = model.predict_proba(Q)',
            ]
            model = training.SelfTrainingClassifier(
                svc(kernel=affine_kernel if callable_kernel else 'rbf',
                    gamma=.5, probability=True, random_state=42, tol=1e-8))
            for threshold, offset in ((.65, 0), (.98, 100)):
                targets = np.where(y == -1, -1, y + offset)
                model.set_params(threshold=threshold).fit(X, targets)
                assert (model.labeled_iter_ > 0).any() == (offset == 0)
                lines += [
                    f'    _ = model.set_params(threshold={threshold}).fit(X, {ints(targets)})',
                    f'    assert_equal(model.classes_, {ints(model.classes_)})',
                    f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
                    f'    assert_equal(model.n_iter_, {model.n_iter_})',
                    f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
                    f'    assert_equal(model.predict(Q), {ints(model.predict(query))})',
                    f'    assert_equal(model.score(X, {ints(truth + offset)}), {literal(model.score(X, truth + offset))})',
                ]
                for i, label in enumerate(model.transduction_):
                    lines.append(f'    assert_equal(model.transduction_[{i}].value(), {label})'
                                 if label != -1 else f'    assert_true(not model.transduction_[{i}])')
                lines += check_array('model.predict_proba(Q)', model.predict_proba(query), DIRECT_SVC_TOLERANCE)
                lines += check_array('model.predict_log_proba(Q)', model.predict_log_proba(query), DIRECT_SVC_TOLERANCE)
                decision = model.decision_function(query)
                lines.append(f'    assert_equal(model.decision_function(Q).ndim, {decision.ndim})')
                decision = decision.reshape(len(query), -1)
                lines += check_array(
                    f'model.decision_function(Q).reshape(Shape({len(query)}, {decision.shape[1]}))',
                    decision, DIRECT_SVC_TOLERANCE)
            lines += svc_score_weights_case(model, X, dtype)
            lines += [
                '    var cloned = model.__sklearn_clone__()',
                '    assert_true(not cloned.__sklearn_is_fitted__())',
                '    assert_true(not base.estimator.__sklearn_is_fitted__())',
                '    assert_true(not cloned.estimator.value().estimator.__sklearn_is_fitted__())',
                '    assert_true(cloned.estimator.value().estimator.probability.enabled())',
                '    assert_equal(cloned.estimator.value().estimator.random_state, 42)',
                '    assert_equal(cloned.threshold, .98)',
                '    assert_equal(cloned.get_metadata_routing().score.requested_name().value(), "validation_weights")',
            ]
            if callable_kernel:
                lines += [
                    '    assert_equal(cloned.estimator.value().provider.offset, 0.5)',
                    '    cloned.estimator.value().provider.offset = 2.0',
                    '    assert_equal(model.estimator.value().provider.offset, 0.5)',
                ]
            yield name, '\n'.join(lines)


def floating_svc_pipeline_cases(training, svc, *, callable_kernel):
    rng = np.random.default_rng(DIRECT_SVC_SEED)
    centers = [[-3., -1.], [3., -1.], [0., 4.]]
    features = np.concatenate([rng.normal(center, .7, (12, 2)) for center in centers])
    truth = np.repeat([-7, -1, 12], 12)
    # sklearn reserves -1, so shift all real labels without changing their order.
    oracle_targets = (truth + 100).reshape(3, 12)
    oracle_targets[:, 8:] = -1
    oracle_targets = oracle_targets.ravel()
    for dtype, scalar in (('float32', 'Float32'), ('float64', 'Float64')):
        X = features.astype(dtype)
        query = (features[1::3] + .25).astype(dtype)
        pipeline = make_pipeline(
            StandardScaler(),
            training.SelfTrainingClassifier(
                svc(kernel=affine_kernel if callable_kernel else 'rbf',
                    gamma=.5, probability=True, random_state=42, tol=1e-8),
                threshold=.65,
            ),
        ).fit(X, oracle_targets)
        model = pipeline[-1]
        assert np.any(model.labeled_iter_ > 0)

        def typed_labels(values, *, tagged=False, shift=0):
            element = f'Optional[{scalar}]' if tagged else scalar
            entries = ', '.join(
                f'{element}()' if tagged and value == -1 else f'{element}({int(value) + shift}.0)'
                for value in values
            )
            return f'List[{element}]([{entries}])'

        suffix = '[dtype=DType.float32]' if dtype == 'float32' else ''
        provider = ', AffineKernel(0.5)' if callable_kernel else ''
        kernel = '"callable"' if callable_kernel else '"rbf"'
        kind = 'callable' if callable_kernel else 'builtin'
        name = f'floating_{kind}_svc_pipeline_{dtype}'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype) + array('Q', query, dtype)
        lines += [
            f'    var svc = SVC[{scalar}](kernel={kernel}, gamma=.5, probability=True, random_state=42, tol=1e-8)',
            f'    var base = adapt_floating_svc{suffix}(svc^{provider})',
            '    var model = SelfTrainingClassifier(base^, threshold=.65)',
            f'    var pipe = make_pipeline(StandardScaler[DType.{dtype}](), model^)',
            f'    var y = {typed_labels(oracle_targets, tagged=True, shift=-100)}',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = pipe.predict(Q)',
            '    _ = pipe.fit(X, y)',
            f'    assert_equal(pipe.get_classes(), {typed_labels(model.classes_, tagged=True, shift=-100)})',
            f'    assert_equal(pipe.estimator.classes_, {typed_labels(model.classes_, shift=-100)})',
            f'    assert_equal(pipe.estimator.transduction_, {typed_labels(model.transduction_, tagged=True, shift=-100)})',
            f'    assert_equal(pipe.estimator.labeled_iter_, {ints(model.labeled_iter_)})',
            f'    assert_equal(pipe.estimator.n_iter_, {model.n_iter_})',
            f'    assert_equal(pipe.estimator.termination_condition_, "{model.termination_condition_}")',
            f'    assert_equal(pipe.predict(Q), {typed_labels(pipeline.predict(query), shift=-100)})',
            f'    var truth = {typed_labels(truth + 100, tagged=True, shift=-100)}',
            f'    assert_equal(pipe.score(X, truth), {literal(pipeline.score(X, truth + 100))})',
            '    var cloned = pipe.__sklearn_clone__()',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = cloned.get_classes()',
            '    _ = cloned.fit(X, y)',
            '    assert_equal(cloned.predict(Q), pipe.predict(Q))',
            '    _ = cloned.fit(X, truth)',
            '    assert_equal(cloned.estimator.labeled_iter_, List[Int](length=len(truth), fill=0))',
        ]
        lines += check_array('pipe.predict_proba(Q)', pipeline.predict_proba(query), DIRECT_SVC_TOLERANCE)
        yield name, '\n'.join(lines)


def graph_score_routing_cases(graph):
    y = [7, 3, -1, -1]
    truth = [7, 3, 3, 3]
    weights = [1., 2., 3., 4.]
    for name in ('LabelPropagation', 'LabelSpreading'):
        for dtype in ('float64', 'float32'):
            X = np.array([[0.], [1.], [.9], [.1]], dtype=dtype)
            with sklearn.config_context(enable_metadata_routing=True):
                estimator = getattr(graph, name)(gamma=2)
                pipe = make_pipeline(StandardScaler(), estimator).fit(X, y)
                try:
                    pipe.score(X, truth, sample_weight=weights)
                except UnsetMetadataPassedError:
                    pass
                else:
                    raise AssertionError('sklearn accepted weights on an unset request')
                unweighted = pipe.score(X, truth)
                estimator.set_score_request(sample_weight=True)
                weighted = pipe.score(X, truth, sample_weight=weights)
                estimator.set_score_request(sample_weight='validation_weights')
                cloned = sklearn.base.clone(pipe).fit(X, y)
                estimator.set_score_request(sample_weight=False)
                # Pipeline.score injects its default sample_weight=None on this revision.
                routed = process_routing(cloned, 'score', validation_weights=weights)
                transformed = cloned['standardscaler'].transform(X)
                assert cloned[-1].score(transformed, truth, **routed[name.lower()].score) == weighted
                assert unweighted != weighted
            identifier = f'{name.lower()}_score_routing_{dtype}'
            lines = [f'@no_inline\ndef {identifier}() raises:'] + array('X', X, dtype)
            lines += [
                f'    var graph = {name}[DType.{dtype}](gamma=2)',
                '    assert_true(not graph.get_metadata_routing().fit.requested_name())',
                f'    var pipe = make_pipeline(StandardScaler[DType.{dtype}](), graph^)',
                f'    var y = {ints(y)}',
                f'    var truth = {ints(truth)}',
                '    var weights: List[Float64] = [1., 2., 3., 4.]',
                '    var metadata = {"sample_weight": weights.copy()}',
                '    var aliased = {"validation_weights": weights.copy()}',
                '    _ = pipe.fit(X, y)',
                f'    assert_equal(pipe.get_classes(), {ints(pipe.classes_)})',
                f'    assert_equal(pipe.score(X, truth), {literal(unweighted)})',
                '    with assert_raises(contains="UnsetMetadataPassedError"):',
                '        _ = pipe.score(X, truth, metadata=metadata)',
                '    _ = pipe.estimator.set_score_request(sample_weight=True)',
                f'    assert_equal(pipe.score(X, truth, metadata=metadata), {literal(weighted)})',
                '    _ = pipe.estimator.set_score_request(sample_weight="validation_weights")',
                '    _ = pipe.estimator.set_score_request()',
                '    var cloned = pipe.__sklearn_clone__()',
                '    assert_true(not cloned.estimator.__sklearn_is_fitted__())',
                '    _ = pipe.estimator.set_score_request(sample_weight=False)',
                '    with assert_raises(contains="unexpected metadata keys"):',
                '        _ = pipe.score(X, truth, metadata=aliased)',
                f'    assert_equal(pipe.score(X, truth, sample_weight=weights^), {literal(weighted)})',
                '    _ = cloned.fit(X, y)',
                f'    assert_equal(cloned.score(X, truth, metadata=aliased), {literal(weighted)})',
            ]
            yield identifier, '\n'.join(lines)


def self_training_score_routing_cases(training, configurations):
    features = [[0.], [.2], [2.], [2.2], [.1], [2.1]]
    weights = [1., 2., 3., 4., 5., 6.]
    for name, dtype, classifier, base, adapter, strings in configurations:
        X = np.array(features, dtype=dtype)
        if strings:
            y = np.array(['z', 'z', '-1', '-1', -1, -1], dtype=object)
            truth = ['z', '-1', '-1', '-1', 'z', '-1']
            targets = ': List[Optional[String]] = [String("z"), String("z"), String("-1"), String("-1"), None, None]'
            labels = ': List[Optional[String]] = [String("z"), String("-1"), String("-1"), String("-1"), String("z"), String("-1")]'
        else:
            y = [7, 7, 3, 3, -1, -1]
            truth = [7, 3, 3, 3, 7, 3]
            targets, labels = f": List[Int] = {y}", f": List[Int] = {truth}"

        with sklearn.config_context(enable_metadata_routing=True):
            model = training.SelfTrainingClassifier(classifier, threshold=.9)
            pipeline = make_pipeline(StandardScaler(), model).fit(X, y)
            transformed = pipeline[0].transform(X)
            unweighted = model.score(transformed, truth)
            classifier.set_score_request(sample_weight=True)
            weighted = model.score(transformed, truth, sample_weight=weights)
            classifier.set_score_request(sample_weight='validation_weights')
            cloned = sklearn.base.clone(pipeline).fit(X, y)
            assert cloned[-1].score(transformed, truth, validation_weights=weights) == weighted
            assert unweighted != weighted

        name = f'self_training_score_routing_{name}_{dtype}'
        request_owner = 'pipe.estimator.estimator.value()'
        shape_error = 'weights must match samples'
        if adapter != 'LogisticRegressionAdapter':
            request_owner += '.estimator'
            shape_error = 'sample_weight'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, dtype)
        lines += array('buffer', [[-99., weight] for weight in weights], dtype)
        if strings:
            adapter = 'ClassifierAdapter[type_of(classifier), String]'
        lines += [
            '    var weights = buffer.view_with_layout(Shape(6), NDArrayStrides(2), 1)',
            f'    var classifier = {base}',
            *(['    _ = classifier.set_fit_request(sample_weight=True)'] if strings else []),
            f'    var model = SelfTrainingClassifier({adapter}(classifier^), threshold=.9)',
            f'    var pipe = make_pipeline(StandardScaler[DType.{dtype}](), model^)',
            f'    var y{targets}',
            f'    var truth{labels}',
            '    var metadata = {"sample_weight": weights.view()}',
            '    var aliased = {"validation_weights": weights.view()}',
            '    assert_true(not pipe.estimator.get_metadata_routing().fit.requested_name())',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = pipe.estimator.score(X, truth, metadata=metadata)',
            '    _ = pipe.fit(X, y)',
            '    var transformed = pipe.transformer.transform(X)',
            f'    assert_equal(pipe.score(X, truth), {literal(unweighted)})',
            '    with assert_raises(contains="UnsetMetadataPassedError"):',
            '        _ = pipe.estimator.score(transformed, truth, metadata=metadata)',
            '    with assert_raises(contains="UnsetMetadataPassedError"):',
            '        _ = pipe.score(X, truth, metadata=metadata)',
            f'    _ = {request_owner}.set_score_request(sample_weight=True)',
            f'    assert_equal(pipe.score(X, truth, metadata=metadata), {literal(weighted)})',
            f'    with assert_raises(contains="{shape_error}"):',
            '        _ = pipe.estimator.score(transformed, truth, sample_weight=buffer.view())',
            f'    var short_weights = zeros[DType.{dtype}](Shape(1))',
            f'    with assert_raises(contains="{shape_error}"):',
            '        _ = pipe.estimator.score(transformed, truth, sample_weight=short_weights^)',
            f'    _ = {request_owner}.set_score_request(sample_weight="validation_weights")',
            '    var cloned = pipe.__sklearn_clone__()',
            '    assert_true(not cloned.estimator.__sklearn_is_fitted__())',
            f'    _ = {request_owner}.set_score_request(sample_weight=False)',
            '    with assert_raises(contains="unexpected metadata keys"):',
            '        _ = pipe.score(X, truth, metadata=aliased)',
            f'    assert_equal(pipe.score(X, truth, sample_weight=weights.view()), {literal(weighted)})',
            '    _ = cloned.fit(X, y)',
            f'    assert_equal(cloned.score(X, truth, metadata=aliased), {literal(weighted)})',
            '    var table = ColumnTable(transformed, ["distance"])',
            '    _ = cloned.estimator.fit(table, y)',
            f'    assert_equal(cloned.estimator.score(table, truth, metadata=aliased), {literal(weighted)})',
        ]
        if strings:
            lines += [
                '    var missing = truth.copy()',
                '    missing[0] = None',
                '    with assert_raises(contains="requires a label for every row"):',
                '        _ = cloned.estimator.score(table, missing, metadata=aliased)',
                '    var raw: List[String] = ["z", "-1", "-1", "-1", "z", "-1"]',
                f'    assert_equal(cloned.estimator.score(table, raw, sample_weight=weights.view()), {literal(weighted)})',
            ]
        yield name, '\n'.join(lines)


def integral_label_pipeline_cases(training, logistic):
    rng = np.random.default_rng(LOGISTIC_SEED)
    X = np.concatenate([rng.normal(center, .3, (7, 2))
                        for center in ((-3, -2), (3, -2), (0, 4))])
    codes = np.repeat(np.arange(3), 7)
    labeled = np.tile([True, True, True, False, False, False, False], 3)
    scoring_codes = np.roll(codes, 1)
    for dtype, scalar, vocabulary, read_classes in (
        ('int', 'Int', [-8, -1, 5], False),
        ('int32', 'Int32', [-8, -1, 5], False),
        ('int64', 'Int64', [-8, -1, 5], False),
        ('uint64', 'UInt64', [2**53, 2**53 + 1, 2**53 + 2], False),
        ('uint64', 'UInt64', [2**63 - 3, 2**63 - 2, 2**63 - 1], True),
    ):
        def labels(values, *, tagged=False):
            entries = []
            for value in values:
                if tagged and value == -1:
                    entries.append(f'Optional[{scalar}]()')
                    continue
                entry = f'{scalar}({vocabulary[int(value)]})'
                entries.append(f'Optional({entry})' if tagged else entry)
            element = f'Optional[{scalar}]' if tagged else scalar
            return f'List[{element}]([' + ', '.join(entries) + '])'

        # Ordered codes let sklearn reserve -1 and keep its class order.
        y = np.where(labeled, codes, -1)
        model = training.SelfTrainingClassifier(logistic(C=10, tol=1e-9))
        pipeline = make_pipeline(StandardScaler(), model)
        name = f'integral_label_pipeline_{dtype}'
        if read_classes:
            name += '_reader'
        lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X)
        if scalar == 'Int':
            lines += [
                '    var base = LogisticRegressionAdapter(LogisticRegression(C=10, tol=1e-9))',
                '    var default_model = SelfTrainingClassifier[type_of(base)](base.copy())',
                '    comptime assert type_of(default_model).Target == List[Int]',
                '    var model = SelfTrainingClassifier[type_of(base), integer_sentinel=False](base^)',
                '    comptime assert type_of(model).Target == List[Optional[Int]]',
            ]
        else:
            reader = ', read_uint64_classes' if read_classes else ''
            lines += [
                f'    var base = adapt_integral_classifier(LogisticRegression[label_dtype=DType.{dtype}](C=10, tol=1e-9){reader})',
                '    var model = SelfTrainingClassifier(base^)',
            ]
        lines += [
            '    var pipe = make_pipeline(StandardScaler(), model^)',
            f'    var y = {labels(y, tagged=True)}',
            f'    var scoring_y = {labels(scoring_codes, tagged=True)}',
            '    with assert_raises(contains="NotFittedError"):',
            '        _ = pipe.predict(X)',
        ]
        if scalar == 'Int':
            lines += [
                '    with assert_raises(contains="use None for an unlabeled tagged integer target"):',
                '        _ = default_model.fit(X, y)',
            ]
        for threshold in (.7, .9999):
            model.set_params(threshold=threshold)
            pipeline.fit(X, y)
            assert (model.labeled_iter_ > 0).any() == (threshold == .7)
            lines += [
                f'    _ = pipe.estimator.set_params(threshold={threshold})',
                '    _ = pipe.fit(X, y)',
                f'    assert_equal(pipe.get_classes(), {labels(model.classes_, tagged=True)})',
                f'    assert_equal(pipe.estimator.classes_, {labels(model.classes_)})',
                f'    assert_equal(pipe.estimator.transduction_, {labels(model.transduction_, tagged=True)})',
                f'    assert_equal(pipe.estimator.labeled_iter_, {ints(model.labeled_iter_)})',
                f'    assert_equal(pipe.estimator.n_iter_, {model.n_iter_})',
                f'    assert_equal(pipe.estimator.termination_condition_, "{model.termination_condition_}")',
                f'    assert_equal(pipe.predict(X), {labels(pipeline.predict(X))})',
                f'    assert_equal(pipe.score(X, scoring_y), {literal(pipeline.score(X, scoring_codes))})',
            ]
            lines += check_array('pipe.predict_proba(X)', pipeline.predict_proba(X),
                                 LOGISTIC_TOLERANCES['float64']['probability'])
        if scalar == 'Int':
            lines += [
                '    var scaled = pipe.transformer.transform(X)',
                f'    assert_equal(pipe.estimator.score(scaled, {labels(scoring_codes)}), {literal(pipeline.score(X, scoring_codes))})',
            ]
        lines += [
            '    var cloned = pipe.__sklearn_clone__()',
            '    assert_true(not cloned.estimator.__sklearn_is_fitted__())',
            '    assert_equal(cloned.estimator.threshold, .9999)',
            '    _ = cloned.fit(X, y)',
            '    assert_equal(cloned.predict(X), pipe.predict(X))',
            '    scoring_y[0] = None',
            '    with assert_raises(contains="requires a label for every row"):',
            '        _ = cloned.score(X, scoring_y)',
        ]
        yield name, '\n'.join(lines)


INTEGRAL_LABEL_IMPORTS = '''
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import adapt_integral_classifier

def read_uint64_classes(
    estimator: LogisticRegression[label_dtype=DType.uint64],
) raises -> NDArray[DType.uint64]:
    return estimator.get_classes()
'''


NEIGHBORS_IMPORTS = '''
from moxie.neighbors import KNeighborsClassifier
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler

comptime Neighbor = KNeighborsClassifier[Y=NDArray[DType.int64]]
comptime NeighborAdapter = NumericClassifierAdapter[Neighbor]

def neighbor_classes(estimator: Neighbor) raises -> Neighbor.Target:
    if len(estimator.classes_) != 1:
        raise Error("ValueError: expected one fitted class vector")
    return estimator.classes_[0].copy()
'''


def neighbors_classifier_case(training):
    from sklearn.neighbors import _base

    if Path(_base.__file__).read_bytes() != pinned_source(NEIGHBORS_BASE).read_bytes():
        raise RuntimeError(f'support wheel source drift: {NEIGHBORS_BASE}')
    neighbors = reference('reference_neighbors', NEIGHBORS_CLASSIFICATION)
    X = np.array([[-3.1], [-2.8], [-3.0], [-0.1], [0.2], [0.0], [3.8], [4.2], [4.0]])
    query = np.array([[-3.2], [-1.47], [2.03], [4.1]])
    y = [7, 7, -1, 3, 3, -1, 11, 11, -1]
    refit_y = [23 if label == 11 else label for label in y]
    truth = [7, 7, 11, 11]
    model = make_pipeline(
        StandardScaler(),
        training.SelfTrainingClassifier(
            neighbors.KNeighborsClassifier(n_neighbors=3, weights='distance', algorithm='brute'),
        ),
    ).fit(X, y)
    fitted = model[-1]
    assert fitted.termination_condition_ == 'all_labeled'
    probabilities = model.predict_proba(query)
    assert np.any((probabilities > 0) & (probabilities < 1))
    refit = sklearn.base.clone(model).fit(X, refit_y)
    name = 'knn_self_training_pipeline'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    lines += [
        '    var native = Neighbor(n_neighbors=3, weights="distance", algorithm="brute")',
        '    var base = NeighborAdapter(native^, neighbor_classes)',
        '    var model = SelfTrainingClassifier(base^)',
        '    var pipe = make_pipeline(StandardScaler(), model^)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = pipe.predict_proba(query)',
        f'    _ = pipe.fit(X, {ints(y)})',
        f'    assert_equal(pipe.get_classes(), {ints(model.classes_)})',
        f'    assert_equal(pipe.estimator.labeled_iter_, {ints(fitted.labeled_iter_)})',
        f'    assert_equal(pipe.estimator.n_iter_, {fitted.n_iter_})',
        f'    assert_equal(pipe.estimator.termination_condition_, "{fitted.termination_condition_}")',
        f'    var expected_labels = {ints(fitted.transduction_)}',
        '    for i in range(len(expected_labels)):',
        '        assert_equal(pipe.estimator.transduction_[i].value(), expected_labels[i])',
        f'    assert_equal(pipe.predict(query), {ints(model.predict(query))})',
        f'    assert_equal(pipe.score(query, {ints(truth)}), {literal(model.score(query, truth))})',
    ]
    lines += check_array('pipe.predict_proba(query)', probabilities, NEIGHBORS_PROBABILITY_TOLERANCE)
    lines += [
        '    var cloned = pipe.__sklearn_clone__()',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.get_classes()',
        f'    _ = cloned.fit(X, {ints(refit_y)})',
        f'    assert_equal(cloned.get_classes(), {ints(refit.classes_)})',
        f'    assert_equal(cloned.predict(query), {ints(refit.predict(query))})',
        f'    assert_equal(pipe.get_classes(), {ints(model.classes_)})',
    ]
    lines += check_array('cloned.predict_proba(query)', refit.predict_proba(query), NEIGHBORS_PROBABILITY_TOLERANCE)
    lines += [
        f'    _ = cloned.fit(X, {ints(y)})',
        f'    assert_equal(cloned.get_classes(), {ints(model.classes_)})',
        '    var pairwise = Neighbor(metric="precomputed")',
        '    var pairwise_base = NeighborAdapter(pairwise^, neighbor_classes)',
        '    var pairwise_model = SelfTrainingClassifier(pairwise_base^)',
        '    with assert_raises(contains="precomputed pairwise input"):',
        f'        _ = pairwise_model.fit(zeros[DType.float64](Shape({len(X)}, {len(X)})), {ints(y)})',
        '    for count in List[Int]([0, 2]):',
        '        var outputs = List[NDArray[DType.float64]]()',
        '        for _ in range(count):',
        '            outputs.append(zeros[DType.float64](Shape(1, 2)))',
        '        with assert_raises(contains="one probability matrix"):',
        '            _ = NeighborAdapter._probability_response(outputs^)',
    ]
    return name, '\n'.join(lines)


BOOLEAN_LABEL_IMPORTS = '''
from moxie.naive_bayes import NumericDomain
from moxie.semi_supervised import adapt_boolean_classifier

comptime BooleanGraph = LabelPropagation[DType.float64, RBFAffinity[DType.float64], Bool]
comptime UnscoredBooleanGraph = UnscoredClassifier[L=Bool]

def boolean_graph_classes(base: UnscoredBooleanGraph) raises -> List[Bool]:
    return base.model.get_classes()
'''


def boolean_classifier_cases(training, graph, nb, lda, logistic):
    gaussian = 'ClassifierAdapter(GaussianNB[NumericDomain[DType.bool]]())'
    yield boolean_classifier_case(training, nb.GaussianNB(), gaussian, 'gaussian_nb', 2e-9)
    yield boolean_classifier_case(training, nb.GaussianNB(), gaussian, 'gaussian_nb', 2e-9, nested=True)
    yield boolean_classifier_case(
        training, lda(), 'adapt_boolean_classifier(LinearDiscriminantAnalysis[DType.float64, Bool]())',
        'lda', LDA_PROBABILITY_TOLERANCE,
    )
    yield boolean_classifier_case(
        training, logistic(C=4),
        'ClassifierAdapter(LogisticRegression[label_dtype=DType.bool](C=4))',
        'logistic', LOGISTIC_TOLERANCES['float64']['probability'], nested=True,
    )
    yield unscored_boolean_classifier_case(training, graph)


def unscored_boolean_classifier_case(training, graph):
    X = np.array([[-3.], [-2.], [-1.9], [1.9], [2.], [3.]])
    query = np.array([[-2.3], [0.1], [2.3]])
    y = [0, 0, -1, -1, 1, 1]
    inner = training.SelfTrainingClassifier(graph.LabelPropagation(gamma=2))
    model = training.SelfTrainingClassifier(inner).fit(X, y)
    probabilities = model.predict_proba(query)
    assert model.termination_condition_ == 'all_labeled'
    name = 'nested_self_training_with_boolean_class_reader'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    lines += [
        '    var base = UnscoredBooleanGraph(BooleanGraph(gamma=2), True)',
        '    comptime assert not conforms_to(type_of(base), SupervisedScorer)',
        '    var inner = SelfTrainingClassifier(adapt_boolean_classifier(base^, boolean_graph_classes))',
        '    var model = SelfTrainingClassifier(adapt_boolean_classifier(inner^))',
        '    comptime assert type_of(model).Target == List[Optional[Bool]]',
        '    comptime assert not conforms_to(type_of(model), SupervisedScorer)',
        '    assert_equal(model.has_predict_proba(), False)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = model.get_classes()',
        '    var y: List[Optional[Bool]] = [False, False, None, None, True, True]',
        '    _ = model.fit(X, y)',
        '    assert_true(model.has_predict_proba())',
        '    var classes: List[Optional[Bool]] = [False, True]',
        '    assert_equal(model.get_classes(), classes)',
        '    var transduction: List[Optional[Bool]] = [False, False, False, True, True, True]',
        '    assert_equal(model.transduction_, transduction)',
        f'    assert_equal(model.labeled_iter_, {ints(model.labeled_iter_)})',
        f'    assert_equal(model.n_iter_, {model.n_iter_})',
        f'    assert_equal(model.termination_condition_, "{model.termination_condition_}")',
        '    var predictions: List[Bool] = [False, True, True]',
        '    assert_equal(model.predict(query), predictions)',
    ]
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_array_equal(model.transduction_, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(model.predict(query), [0, 1, 1])
    lines += check_array('model.predict_proba(query)', probabilities, 2e-9)
    lines += [
        '    var cloned = model.__sklearn_clone__()',
        '    assert_equal(cloned.has_predict_proba(), False)',
        '    _ = cloned.fit(X, y)',
        '    assert_equal(cloned.get_classes(), classes)',
        '    assert_equal(cloned.predict(query), predictions)',
    ]
    lines += check_array('cloned.predict_proba(query)', probabilities, 2e-9)
    return name, '\n'.join(lines)


def boolean_classifier_case(training, base, native_base, name, tolerance, *, nested=False):
    X = np.array([[-4.], [-3.], [-2.], [2.], [3.], [4.]])
    query = np.array([[-3.5], [.2], [-.3]])
    # The pinned wrapper needs -1 for missing labels, so encode False/True as 0/1.
    y = [0, -1, 0, 1, -1, 1]
    refit_y = [1, -1, 1, 0, -1, 0]
    truth = [0, 0, 0]
    if nested:
        base = training.SelfTrainingClassifier(base)
    model = make_pipeline(StandardScaler(), training.SelfTrainingClassifier(base)).fit(X, y)
    fitted = model[-1]
    assert fitted.termination_condition_ == 'all_labeled'
    probabilities = model.predict_proba(query)
    assert np.any((probabilities > 0.1) & (probabilities < 0.9))
    refit = sklearn.base.clone(model).fit(X, refit_y)

    def boolean(label):
        return 'True' if label else 'False'

    def labels(values):
        return 'List[Bool]([' + ', '.join(map(boolean, values)) + '])'

    def targets(values):
        entries = ('Optional[Bool]()' if value == -1 else f'Optional[Bool]({boolean(value)})' for value in values)
        return 'List[Optional[Bool]]([' + ', '.join(entries) + '])'

    name += '_self_training_boolean_pipeline'
    if nested:
        name += '_nested'
    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X) + array('query', query)
    lines.append(f'    var base = {native_base}')
    if nested:
        lines += [
            '    var inner = SelfTrainingClassifier(base^)',
            '    var outer_base = adapt_boolean_classifier(inner^)',
            '    var model = SelfTrainingClassifier(outer_base^)',
        ]
    else:
        lines.append('    var model = SelfTrainingClassifier(base^)')
    lines += [
        '    comptime assert type_of(model).Target == List[Optional[Bool]]',
        '    var pipe = make_pipeline(StandardScaler(), model^)',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = pipe.get_classes()',
        f'    _ = pipe.fit(X, {targets(y)})',
        f'    assert_equal(pipe.get_classes(), {targets(model.classes_)})',
        f'    assert_equal(pipe.estimator.transduction_, {targets(fitted.transduction_)})',
        f'    assert_equal(pipe.estimator.labeled_iter_, {ints(fitted.labeled_iter_)})',
        f'    assert_equal(pipe.estimator.n_iter_, {fitted.n_iter_})',
        f'    assert_equal(pipe.estimator.termination_condition_, "{fitted.termination_condition_}")',
        f'    assert_equal(pipe.predict(query), {labels(model.predict(query))})',
        f'    assert_equal(pipe.score(query, {targets(truth)}), {literal(model.score(query, truth))})',
        '    with assert_raises(contains="requires a label for every row"):',
        f'        _ = pipe.score(query, {targets([-1, 0, 0])})',
    ]
    lines += check_array('pipe.predict_proba(query)', probabilities, tolerance)
    lines += [
        '    var cloned = pipe.__sklearn_clone__()',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.get_classes()',
        f'    _ = cloned.fit(X, {targets(refit_y)})',
        f'    assert_equal(cloned.predict(query), {labels(refit.predict(query))})',
        f'    assert_equal(pipe.predict(query), {labels(model.predict(query))})',
        f'    _ = cloned.fit(X, {targets(y)})',
        f'    assert_equal(cloned.predict(query), {labels(model.predict(query))})',
    ]
    return name, '\n'.join(lines)


TREE_IMPORTS = '''
from moxie.metadata_routing import FitScoreMetadataRequestProvider
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from moxie.semi_supervised import adapt_integral_classifier
from moxie.tree import DecisionTreeClassifier
from numojo import NDArrayStrides

def tree_classes[dtype: DType](
    estimator: DecisionTreeClassifier[label_dtype=dtype],
) raises -> DecisionTreeClassifier[label_dtype=dtype].Target:
    if len(estimator.classes_) != 1:
        raise Error("ValueError: expected one fitted class vector")
    return estimator.classes_[0].copy()
'''


def tree_classifier_cases(training):
    tree = reference('sklearn.tree._moxie_reference_classes', 'sklearn/tree/_classes.py')
    for label_dtype in ('int64', 'float32', 'float64'):
        yield tree_classifier_case(training, tree, label_dtype)
    yield tree_classifier_case(training, tree, 'int64', tagged_int=True)


def tree_classifier_case(training, tree, label_dtype, *, tagged_int=False):
    X = np.array([[-3], [-2], [-2], [-2], [-2], [-1], [0], [1], [2], [3]], dtype=np.float32)
    query = np.array([[-3], [-2], [0], [1], [3]], dtype=np.float32)
    y = [7, 7, 3, 7, 7, -1, 3, -1, 11, 11]
    refit_y = [23 if label == 11 else label for label in y]
    truth = [7, 3, 3, 11, 11]
    model = make_pipeline(
        StandardScaler(),
        training.SelfTrainingClassifier(tree.DecisionTreeClassifier(random_state=0)),
    ).fit(X, y)
    fitted = model[-1]
    assert fitted.termination_condition_ == 'all_labeled'
    weights = np.array([1., 9., 2., 4., 8.], dtype=np.float32)
    transformed = model[0].transform(query)
    weighted_score = fitted.estimator_.score(transformed, truth, sample_weight=weights)
    assert weighted_score != model.score(query, truth)
    with np.testing.assert_raises(ValueError):
        fitted.estimator_.score(transformed, truth, sample_weight=weights[:, None])
    probabilities = model.predict_proba(query)
    assert np.any((probabilities > 0) & (probabilities < 1))
    refit = sklearn.base.clone(model).fit(X, refit_y)
    name = f'tree_self_training_pipeline_{label_dtype}_labels'
    if tagged_int:
        name += '_tagged'
    uses_sentinel = label_dtype == 'int64' and not tagged_int
    if uses_sentinel:
        base = 'NumericClassifierAdapter[Tree]'
        labels = targets = classes = ints
    else:
        base = 'adapt_integral_classifier' if tagged_int else 'adapt_floating_classifier'
        label_type = {'int64': 'Int64', 'float32': 'Float32', 'float64': 'Float64'}[label_dtype]
        # sklearn treats -1 as missing. Decode its smallest real class to -1
        # and keep adjacent Int64 classes that would collapse through Float64.
        decoded = {3: -1}
        if tagged_int:
            decoded.update({7: 2**53, 11: 2**53 + 1, 23: 2**53 + 2})

        def label(code):
            return f'{label_type}({decoded.get(code, code)})'

        def labels(codes):
            return f'List[{label_type}]([' + ', '.join(map(label, codes)) + '])'

        def targets(codes):
            values = ('None' if code == -1 else f'Optional({label(code)})' for code in codes)
            return f'List[Optional[{label_type}]]([' + ', '.join(values) + '])'

        classes = targets

    lines = [f'@no_inline\ndef {name}() raises:'] + array('X', X, 'float32') + array('query', query, 'float32')
    lines += array('weight_buffer', np.column_stack((np.full_like(weights, -99), weights)), 'float32')
    lines += [
        f'    comptime Tree = DecisionTreeClassifier[label_dtype=DType.{label_dtype}]',
        f'    var base = {base}(Tree(random_state=0), tree_classes[DType.{label_dtype}])',
        '    var model = SelfTrainingClassifier(base^)',
        '    comptime assert not conforms_to(type_of(model), FitScoreMetadataRequestProvider)',
        '    var pipe = make_pipeline(StandardScaler[DType.float32](), model^)',
        f'    var y = {targets(y)}',
        f'    var refit_y = {targets(refit_y)}',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = pipe.predict_proba(query)',
        '    _ = pipe.fit(X, y)',
        f'    assert_equal(pipe.get_classes(), {classes(model.classes_)})',
        f'    assert_equal(pipe.estimator.labeled_iter_, {ints(fitted.labeled_iter_)})',
        f'    assert_equal(pipe.estimator.n_iter_, {fitted.n_iter_})',
        f'    assert_equal(pipe.estimator.termination_condition_, "{fitted.termination_condition_}")',
        f'    var expected = {labels(fitted.transduction_)}',
        '    for i in range(len(expected)):',
        '        assert_equal(pipe.estimator.transduction_[i].value(), expected[i])',
        f'    assert_equal(pipe.predict(query), {labels(model.predict(query))})',
        f'    var truth = {targets(truth)}',
        f'    assert_equal(pipe.score(query, truth), {literal(model.score(query, truth))})',
        f'    var weights = weight_buffer.view_with_layout(Shape({len(weights)}), NDArrayStrides(2), 1)',
        f'    assert_equal(pipe.score(query, truth, sample_weight=weights.view()), {literal(weighted_score)})',
        '    with assert_raises(contains="ValueError"):',
        '        _ = pipe.score(query, truth, sample_weight=weight_buffer.view())',
    ]
    if not uses_sentinel:
        lines += [
            '    var transformed = pipe.transformer.transform(query)',
            f'    var raw_truth = {labels(truth)}',
            f'    assert_equal(pipe.estimator.score(transformed, raw_truth, sample_weight=weights.view()), {literal(weighted_score)})',
            '    var missing_truth = truth.copy()',
            '    missing_truth[0] = None',
            '    with assert_raises(contains="requires a label for every row"):',
            '        _ = pipe.score(query, missing_truth, sample_weight=weights.view())',
        ]
    lines += check_array('pipe.predict_proba(query)', probabilities, 0.0)
    lines += ['    var log_proba = pipe.predict_log_proba(query)']
    for i, value in enumerate(model.predict_log_proba(query).ravel()):
        if np.isneginf(value):
            lines.append(f'    assert_equal(log_proba.unsafe_get({i}), {literal(value)})')
        else:
            lines.append(f'    assert_true(abs(log_proba.unsafe_get({i}) - ({literal(value)})) <= 1e-12)')
    lines += [
        '    var cloned = pipe.__sklearn_clone__()',
        '    with assert_raises(contains="NotFittedError"):',
        '        _ = cloned.get_classes()',
        '    _ = cloned.fit(X, refit_y)',
        f'    assert_equal(cloned.get_classes(), {classes(refit.classes_)})',
        f'    assert_equal(cloned.predict(query), {labels(refit.predict(query))})',
        f'    assert_equal(pipe.get_classes(), {classes(model.classes_)})',
    ]
    lines += check_array('cloned.predict_proba(query)', refit.predict_proba(query), 0.0)
    lines += [
        '    _ = cloned.fit(X, y)',
        f'    assert_equal(cloned.get_classes(), {classes(model.classes_)})',
        f'    assert_equal(cloned.score(query, truth, sample_weight=weights.view()), {literal(weighted_score)})',
    ]
    return name, '\n'.join(lines)


def run_batch(name, preamble, cases, fixtures):
    entry = 'def main() raises:\n' + '\n'.join(f'    {case}()\n    print("PASS {case}")' for case in cases)
    path = OUT / f'oracle_cases_{name}.mojo'
    path.write_text('\n\n'.join([preamble, *fixtures, entry]) + '\n')
    binary = f'parity_estimators_{name}'
    compile_file(ROOT, path, binary)
    return run(ROOT / 'builds' / binary, check=False)


def main(named_inputs=False, integral_labels=False, unscored_classifier=False,
         neighbors_classifier=False, tree_classifier=False, boolean_labels=False,
         svc_probability_availability=False):
    assert subprocess.check_output(['git', '-C', str(REFERENCE), 'rev-parse', 'HEAD'], text=True).strip() == REVISION
    OUT.mkdir(parents=True, exist_ok=True)
    routing_hashes = {}
    for relative in GRAPH_ROUTING_SOURCES:
        expected = pinned_source(relative).read_bytes()
        installed = Path(sklearn.__file__).parent.parent / relative
        if installed.read_bytes() != expected:
            raise RuntimeError(f'support wheel source drift: {relative}')
        routing_hashes[relative] = hashlib.sha256(expected).hexdigest()
    training = reference('reference_training', 'sklearn/semi_supervised/_self_training.py')
    graph = reference('reference_graph', 'sklearn/semi_supervised/_label_propagation.py')
    preamble = '''from std.testing import assert_equal, assert_true, assert_raises
from std.math import abs, isnan
from numojo import NDArray, Shape, zeros
from moxie.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier, GraphClassifierAdapter, GaussianNBAdapter, LogisticRegressionAdapter, CalibratedClassifierAdapter, SVCAdapter, ClassifierAdapter, NumericClassifierAdapter
from moxie.semi_supervised import adapt_floating_classifier
from moxie.discriminant_analysis import LinearDiscriminantAnalysis
from moxie.compose import ColumnTable
from moxie.calibration import CalibratedClassifierCV, adapt_classifier
from moxie.svm import SVC
from moxie.linear_model import LogisticRegression
from moxie.semi_supervised._contracts import DenseAffinity, ZeroMassPolicy
from moxie.semi_supervised._affinity import RBFAffinity
from moxie.semi_supervised._probability import RowNormalizer
from moxie._nb_gaussian import GaussianNB
from moxie.naive_bayes import BernoulliNB
from moxie._naive_bayes_dense import IntListDomain

@no_inline
def check_matrix(actual: NDArray[DType.float64], expected: List[Float64], rows: Int, columns: Int, tolerance: Float64) raises:
    assert_equal(actual.shape[0], rows)
    assert_equal(actual.shape[1], columns)
    for i in range(len(expected)):
        if isnan(expected[i]):
            assert_true(isnan(actual.unsafe_get(i)))
        else:
            assert_true(abs(actual.unsafe_get(i) - expected[i]) <= tolerance)

@no_inline
def check_labels(actual: List[Int], expected: List[Int], probabilities: List[Float64], classes: List[Int], tolerance: Float64) raises:
    assert_equal(len(actual), len(expected))
    for i in range(len(actual)):
        if actual[i] == expected[i]:
            continue
        var best = Float64(-1)
        var selected = Float64(-1)
        for j in range(len(classes)):
            best = max(best, probabilities[i * len(classes) + j])
            if classes[j] == actual[i]:
                selected = probabilities[i * len(classes) + j]
        assert_true(selected >= 0 and best - selected <= tolerance)

@fieldwise_init
struct FixtureAffinity(DenseAffinity, Copyable, Movable):
    comptime Input = NDArray[DType.float64]
    var matrix: NDArray[DType.float64]
    def affinity(self, train: Self.Input, query: Self.Input) raises -> NDArray[DType.float64]:
        return self.matrix.copy()

@fieldwise_init
struct CallableRBF[dtype: DType](DenseAffinity, Copyable, Movable):
    comptime Input = NDArray[Self.dtype]
    var gamma: Float64
    def affinity(self, train: Self.Input, query: Self.Input) raises -> NDArray[DType.float64]:
        return RBFAffinity[Self.dtype](self.gamma).affinity(train, query)
'''
    if svc_probability_availability:
        svc, _ = svc_reference()
        for relative in ('sklearn/utils/validation.py', 'sklearn/utils/metaestimators.py'):
            installed = Path(sklearn.__file__).parent.parent / relative
            if installed.read_bytes() != pinned_source(relative).read_bytes():
                raise RuntimeError(f'support wheel source drift: {relative}')
        names, fixtures = zip(*svc_probability_availability_cases(training, svc))
        imports = '\nfrom moxie.pipeline import make_pipeline\nfrom moxie.preprocessing import StandardScaler\n'
        assemble(ROOT)
        result = run_batch('svc_probability_availability', preamble + imports + CALLABLE_SVC_PREAMBLE,
                           names, fixtures)
        (OUT / 'svc_probability_availability.log').write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr, end='')
        result.check_returncode()
        return
    if unscored_classifier:
        names, fixtures = zip(*unscored_classifier_cases(training, graph))
        assemble(ROOT)
        result = run_batch('unscored_classifier', preamble, names, [UNSCORED_CLASSIFIER_FIXTURE, *fixtures])
        (OUT / 'unscored_classifier.log').write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr, end='')
        result.check_returncode()
        return
    if neighbors_classifier:
        name, fixture = neighbors_classifier_case(training)
        assemble(ROOT)
        result = run_batch('neighbors_classifier', preamble + NEIGHBORS_IMPORTS, [name], [fixture])
        (OUT / 'neighbors_classifier.log').write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr, end='')
        result.check_returncode()
        return
    if tree_classifier:
        names, fixtures = zip(*tree_classifier_cases(training))
        assemble(ROOT)
        result = run_batch('tree_classifier', preamble + TREE_IMPORTS, names, fixtures)
        (OUT / 'tree_classifier.log').write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr, end='')
        result.check_returncode()
        return
    # Reuse the logistic owner's pinned source loader and support-wheel checks.
    logistic_oracle = runpy.run_path(str(ROOT.parent / 'linear_model/algorithms/logistic/tests/parity.py'))
    logistic = logistic_oracle['oracle']()
    if boolean_labels:
        nb = reference('reference_nb', 'sklearn/naive_bayes.py')
        lda_oracle = runpy.run_path(str(ROOT.parents[1] / 'tests/discriminant_analysis/oracle.py'))['load']()
        names, fixtures = zip(*boolean_classifier_cases(
            training, graph, nb, lda_oracle['da'].LinearDiscriminantAnalysis, logistic,
        ))
        assemble(ROOT)
        result = run_batch('boolean_labels', preamble + UNSCORED_CLASSIFIER_FIXTURE + BOOLEAN_LABEL_IMPORTS,
                           names, fixtures)
        (OUT / 'boolean_labels.log').write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr, end='')
        result.check_returncode()
        return
    if integral_labels:
        names, fixtures = zip(*integral_label_pipeline_cases(training, logistic))
        assemble(ROOT)
        result = run_batch('integral_labels', preamble + INTEGRAL_LABEL_IMPORTS, names, fixtures)
        (OUT / 'integral_labels.log').write_text(result.stdout + result.stderr)
        print(result.stdout + result.stderr, end='')
        result.check_returncode()
        return
    nb = reference('reference_nb', 'sklearn/naive_bayes.py')
    metrics = reference('reference_metrics', 'sklearn/metrics/_classification.py')
    calibration = reference('reference_calibration', 'sklearn/calibration.py')
    svc, svc_hashes = svc_reference()
    lda_oracle = runpy.run_path(str(ROOT.parents[1] / 'tests/discriminant_analysis/oracle.py'))['load']()
    lda = lda_oracle['da'].LinearDiscriminantAnalysis
    # The pinned 0.24 release highlight uses default LogisticRegression on Iris.
    pinned_source(RELEASE_HIGHLIGHT)
    rng = np.random.RandomState(731)
    source = []
    cases = []
    batches = {}
    fixtures = [
        (np.array([[0.], [1.], [.9], [.1]]), np.array([9, 2, -1, -1])),
        (np.array([[0., 0.]]), np.array([4])),
        (np.array([[0.], [1.], [2.]]), np.array([4, -1, -1])),
        (np.array([[0.], [0.], [100.], [100.]]), np.array([0, 1, -1, -1])),
    ]
    for n, d in [(7, 3), (13, 5), (21, 2)]:
        X = rng.normal(size=(n, d))
        y = np.full(n, -1); y[:3] = [-7, 5, 12]
        fixtures.append((X, y))
    for dtype in ('float64', 'float32'):
        for name in ('LabelPropagation', 'LabelSpreading'):
            for fixture, (X, y) in enumerate(fixtures):
                for gamma, limit, tol in [(0., 30, 1e-3), (0.7, 1000, 1e-8), (20., 1, 0.)]:
                    X = X.astype(dtype)
                    with warnings.catch_warnings(record=True) as recorded:
                        warnings.simplefilter('always')
                        estimator = getattr(graph, name)(gamma=gamma, max_iter=limit, tol=tol).fit(X, y)
                    Q = (X[:min(3, len(X))] + .07).astype(dtype)
                    identifier = f'case_{len(cases)}'
                    lines = [f'@no_inline\ndef {identifier}() raises:'] + array('X', X, dtype) + array('Q', Q, dtype)
                    lines += [f'    var model = {name}[DType.{dtype}](gamma={gamma}, max_iter={limit}, tol={tol})', f'    model.fit(X, {ints(y)})', f'    assert_equal(model.classes_, {ints(estimator.classes_)})', f'    assert_equal(model.n_iter_, {estimator.n_iter_})']
                    lines += check_fit_warnings(recorded)
                    tolerance = '3e-5' if dtype == 'float32' else '2e-9'
                    lines += check_array('model.label_distributions_', estimator.label_distributions_, tolerance)
                    lines += check_labels('model.transduction_', estimator.transduction_, estimator.label_distributions_, estimator.classes_, '3e-7' if dtype == 'float32' else '1e-14')
                    lines += ['    var probabilities = model.predict_proba(Q)'] + check_array('probabilities', estimator.predict_proba(Q), tolerance)
                    lines += check_labels('model.predict(Q)', estimator.predict(Q), estimator.predict_proba(Q), estimator.classes_, '3e-7' if dtype == 'float32' else '1e-14')
                    source.append('\n'.join(lines)); cases.append(identifier)
    for dtype in ('float64', 'float32'):
        for name in ('LabelPropagation', 'LabelSpreading'):
            X = np.array([[0.], [1.], [.9], [.1]], dtype=dtype)
            y = [7, 3, -1, -1]
            target = [7, 3, 3, 3]
            estimator = getattr(graph, name)(gamma=2).fit(X, y)
            prediction = estimator.predict(X)
            identifier = f'case_{len(cases)}'
            lines = [f'@no_inline\ndef {identifier}() raises:'] + array('X', X, dtype)
            lines += [f'    var model = {name}[DType.{dtype}](gamma=2)', f'    model.fit(X, {ints(y)})']
            for weights in ([1., 2., 3., 4.], [1., 2., 3., -1.], [0., 0., 0., 1.],
                            [1., -1., 0., 0.], [1.],
                            [1., 1., 1., np.nan], [1., 1., 1., np.inf], [1., 1., 1., -np.inf]):
                entries = ', '.join(literal(w) for w in weights)
                call = f'model.score(X, {ints(target)}, List[Float64]([{entries}]))'
                try:
                    expected = metrics.accuracy_score(target, prediction, sample_weight=weights)
                except (ValueError, ZeroDivisionError):
                    lines += ['    with assert_raises():', f'        _ = {call}']
                else:
                    lines += [f'    assert_equal({call}, {literal(expected)})']
            source.append('\n'.join(lines)); cases.append(identifier)
    for matrix in [np.array([[1., 1., 0.], [2., 1., 1.], [0., 1., 3.]]), np.diag([1., 2., 3.]), np.array([[1., 2., 0.], [0., 1., 0.], [0., 0., 1.]])]:
        X = np.arange(3.).reshape(-1, 1); y = [0, 1, -1]
        for name in ('LabelPropagation', 'LabelSpreading'):
            estimator = getattr(graph, name)(kernel=lambda a,b: matrix.copy(), max_iter=100, tol=1e-8).fit(X, y)
            identifier = f'case_{len(cases)}'
            lines = [f'@no_inline\ndef {identifier}() raises:'] + array('X', X) + array('matrix', matrix)
            lines += [f'    var model = {name}[DType.float64, FixtureAffinity]("callable", affinity=FixtureAffinity(matrix.copy()), max_iter=100, tol=1e-8)', f'    model.fit(X, {ints(y)})', f'    assert_equal(model.n_iter_, {estimator.n_iter_})', f'    assert_equal(model.classes_, {ints(estimator.classes_)})']
            lines += check_array('model.label_distributions_', estimator.label_distributions_, '2e-9')
            lines += check_labels('model.transduction_', estimator.transduction_, estimator.label_distributions_, estimator.classes_, '1e-14')
            lines += ['    var probabilities = model.predict_proba(X)'] + check_array('probabilities', estimator.predict_proba(X), '2e-9')
            source.append('\n'.join(lines)); cases.append(identifier)
    batches['graph'] = len(cases)
    for name, code in graph_score_routing_cases(graph):
        source.append(code)
        cases.append(name)
    batches['graph_routing'] = len(cases)
    for dtype in ('float64', 'float32'):
        X = np.concatenate([rng.normal(-1, .8, (12, 2)), rng.normal(1, .8, (12, 2))]).astype(dtype)
        y = np.array([0]*4+[-1]*8+[1]*4+[-1]*8)
        for criterion, threshold, k_best, limit in [('threshold', .75, 10, 10), ('threshold', .99999, 10, 10), ('threshold', .75, 10, 0), ('threshold', .75, 10, 1), ('k_best', .75, 3, None), ('k_best', .75, 100, 2)]:
            smoothing = 0.05 if dtype == 'float32' and criterion == 'k_best' else 1e-9
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter('always')
                estimator = training.SelfTrainingClassifier(nb.GaussianNB(var_smoothing=smoothing), criterion=criterion, threshold=threshold, k_best=k_best, max_iter=limit).fit(X, y)
            identifier = f'case_{len(cases)}'
            lines = [f'@no_inline\ndef {identifier}() raises:'] + array('X', X, dtype)
            native_limit = 'None' if limit is None else str(limit)
            lines += [f'    var base = GaussianNBAdapter[DType.{dtype}](GaussianNB[IntListDomain, DType.{dtype}](var_smoothing={smoothing}))', f'    var model = SelfTrainingClassifier[type_of(base), DType.{dtype}](base.copy(), criterion="{criterion}", threshold={threshold}, k_best={k_best}, max_iter={native_limit})', f'    model.fit(X, {ints(y)})', f'    assert_equal(model.n_iter_, {estimator.n_iter_})', f'    assert_equal(model.termination_condition_, "{estimator.termination_condition_}")', f'    assert_equal(model.labeled_iter_, {ints(estimator.labeled_iter_)})', f'    assert_equal(model.classes_, {ints(estimator.classes_)})']
            lines += check_fit_warnings(recorded)
            for i,label in enumerate(estimator.transduction_):
                lines.append(f'    assert_equal(model.transduction_[{i}].value(), {label})' if label != -1 else f'    assert_true(not model.transduction_[{i}])')
            lines += ['    var probabilities = model.predict_proba(X)'] + check_array('probabilities', estimator.predict_proba(X), '5e-5' if dtype == 'float32' else '2e-9')
            lines += [f'    assert_equal(model.predict(X), {ints(estimator.predict(X))})']
            # score delegates to estimator_.score (GaussianNB accuracy); exact count ratio.
            truth = np.where(np.arange(len(y)) < 12, 0, 1)
            lines.append(f'    assert_equal(model.score(X, {ints(truth)}), {literal(estimator.score(X, truth))})')
            source.append('\n'.join(lines));cases.append(identifier)
    for name, code in [
        fully_labeled_warning_case(training, graph),
        *callable_graph_self_training_cases(training, graph),
        bernoulli_self_training_case(training, nb),
        k_best_boundary_case(training, graph),
        *logistic_cases(training, logistic),
        iris_self_training_case(
            training, logistic(), 'LogisticRegressionAdapter(LogisticRegression())',
            'release_highlight_iris_logistic',
        ),
        iris_self_training_case(
            training, lda(), 'NumericClassifierAdapter(LinearDiscriminantAnalysis())',
            'numeric_adapter_iris_lda', LDA_PROBABILITY_TOLERANCE,
        ),
        string_classifier_adapter_case(
            training, lda(), 'classifier_adapter_string_lda', [
                '    comptime Estimator = LinearDiscriminantAnalysis[DType.float64, String]',
                '    def read_classes(estimator: Estimator) -> List[String]:',
                '        return estimator.classes_.copy()',
                '    var base = ClassifierAdapter[Estimator, String](Estimator(), read_classes)',
            ], 'float64', LDA_PROBABILITY_TOLERANCE,
        ),
    ]:
        source.append(code)
        cases.append(name)
    batches['self_training'] = len(cases)
    for name, code in boolean_classifier_cases(training, graph, nb, lda, logistic):
        source.append(code)
        cases.append(name)
    batches['boolean_labels'] = len(cases)
    for dtype, tolerance in (('float64', 2e-9), ('float32', 5e-5)):
        name, code = string_classifier_adapter_case(
            training, make_pipeline(StandardScaler(), nb.GaussianNB()),
            f'classifier_adapter_string_pipeline_{dtype}', [
                f'    var scaler = StandardScaler[DType.{dtype}]()',
                f'    var classifier = GaussianNB[StringDomain, DType.{dtype}]()',
                '    var estimator = make_pipeline(scaler^, classifier^)',
                '    var base = ClassifierAdapter[type_of(estimator), String](estimator^)',
            ], dtype, tolerance,
        )
        source.append(code)
        cases.append(name)
    batches['pipeline_base'] = len(cases)
    for estimator, dtype, tolerance in (
        ('LabelPropagation', 'float64', 2e-9),
        ('LabelSpreading', 'float32', 3e-5),
    ):
        base = make_pipeline(StandardScaler(), getattr(graph, estimator)(gamma=2.0))
        native_graph = f'{estimator}[DType.{dtype}, RBFAffinity[DType.{dtype}], String]'
        name, code = string_classifier_adapter_case(
            training, base,
            f'classifier_adapter_string_pipeline_{estimator.lower()}_{dtype}', [
                f'    var scaler = StandardScaler[DType.{dtype}]()',
                f'    var classifier = {native_graph}(gamma=2.0)',
                '    var pipeline = make_pipeline(scaler^, classifier^)',
                '    with assert_raises(contains="NotFittedError"):',
                '        _ = pipeline.get_classes()',
                '    var base = ClassifierAdapter[type_of(pipeline), String](pipeline^)',
            ], dtype, tolerance,
        )
        source.append(code)
        cases.append(name)
    batches['graph_pipeline_base'] = len(cases)
    for name, code in nested_self_training_cases(training, graph):
        source.append(code)
        cases.append(name)
    batches['nested_self_training'] = len(cases)
    routing_cases = [
        ('string', dtype, nb.GaussianNB(), f'GaussianNB[StringDomain, DType.{dtype}]()',
         'ClassifierAdapter', True)
        for dtype in ('float32', 'float64')
    ]
    routing_cases.append(
        ('int', 'float64', lda(), 'LinearDiscriminantAnalysis()', 'NumericClassifierAdapter', False)
    )
    for name, code in self_training_score_routing_cases(training, routing_cases):
        source.append(code)
        cases.append(name)
    batches['self_training_routing'] = len(cases)
    dedicated_routing_cases = [
        (name, dtype, classifier(), f'{native}[{domain}DType.{dtype}]()', adapter, False)
        for dtype in ('float32', 'float64')
        for name, classifier, native, domain, adapter in (
            ('gaussian', nb.GaussianNB, 'GaussianNB', 'IntListDomain, ', 'GaussianNBAdapter'),
            ('graph', graph.LabelSpreading, 'LabelSpreading', '', 'GraphClassifierAdapter'),
            ('logistic', logistic, 'LogisticRegression', '', 'LogisticRegressionAdapter'),
        )
    ]
    for name, code in self_training_score_routing_cases(training, dedicated_routing_cases):
        source.append(code)
        cases.append(name)
    batches['dedicated_self_training_routing'] = len(cases)
    for name, code in (*calibrated_svc_cases(training, calibration, svc), *direct_svc_cases(training, svc)):
        source.append(code)
        cases.append(name)
    batches['svc'] = len(cases)
    for name, code in direct_svc_cases(training, svc, callable_kernel=True):
        source.append(code)
        cases.append(name)
    batches['callable_svc'] = len(cases)
    floating_svc_batches = {'floating_builtin_svc': False, 'floating_callable_svc': True}
    for batch, callable_kernel in floating_svc_batches.items():
        for name, code in floating_svc_pipeline_cases(training, svc, callable_kernel=callable_kernel):
            source.append(code)
            cases.append(name)
        batches[batch] = len(cases)
    calibrated_numeric_batches = {
        'calibrated_numeric_pipeline': calibrated_numeric_pipeline_cases(training, calibration, nb),
        'calibrated_numeric_list_pipeline': calibrated_numeric_pipeline_cases(training, calibration, nb, svc=svc),
    }
    for batch, fixtures in calibrated_numeric_batches.items():
        for name, code in fixtures:
            source.append(code)
            cases.append(name)
        batches[batch] = len(cases)
    name, code = text_self_training_pipeline_case(training, logistic)
    source.append(code)
    cases.append(name)
    batches['text_pipeline'] = len(cases)
    for name, code in unscored_classifier_cases(training, graph):
        source.append(code)
        cases.append(name)
    batches['unscored_classifier'] = len(cases)
    for name, code in integral_label_pipeline_cases(training, logistic):
        source.append(code)
        cases.append(name)
    batches['integral_labels'] = len(cases)
    name, code = neighbors_classifier_case(training)
    source.append(code)
    cases.append(name)
    batches['neighbors_classifier'] = len(cases)
    for name, code in tree_classifier_cases(training):
        source.append(code)
        cases.append(name)
    batches['tree_classifier'] = len(cases)
    if named_inputs:
        import pandas
        validation_path = 'sklearn/utils/validation.py'
        validation = reference('reference_validation', validation_path)
        training.validate_data = validation.validate_data
        graph.validate_data = validation.validate_data
        for name, code in (*named_input_cases(training, logistic, pandas), *named_graph_cases(graph, pandas)):
            source.append(code)
            cases.append(name)
        batches['named'] = len(cases)
    assemble(ROOT)
    # Separate estimator groups keep specialization within the compiler memory cap.
    batch_counts = {}
    start = 0
    with (OUT / 'native.log').open('w') as log:
        for name, stop in batches.items():
            imports = (
                '\nfrom moxie.pipeline import make_pipeline\n'
                'from moxie.preprocessing import StandardScaler\n'
                if name in calibrated_numeric_batches or name in (
                    'graph_routing', 'pipeline_base', 'graph_pipeline_base',
                    'nested_self_training', 'self_training_routing', 'dedicated_self_training_routing',
                ) else ''
            )
            if name in ('pipeline_base', 'self_training_routing'):
                imports += 'from moxie.naive_bayes import StringDomain\n'
            if name == 'boolean_labels':
                imports += UNSCORED_CLASSIFIER_FIXTURE + BOOLEAN_LABEL_IMPORTS
            if name in calibrated_numeric_batches or name in (
                'self_training_routing', 'dedicated_self_training_routing', 'svc', 'callable_svc',
            ):
                imports += 'from numojo import NDArrayStrides\n'
            if name == 'callable_svc':
                imports += CALLABLE_SVC_PREAMBLE
            if name in floating_svc_batches:
                imports += (
                    '\nfrom moxie.pipeline import make_pipeline\n'
                    'from moxie.preprocessing import StandardScaler\n'
                    'from moxie.semi_supervised import adapt_floating_svc\n'
                )
                if floating_svc_batches[name]:
                    imports += CALLABLE_SVC_PREAMBLE
            if name in calibrated_numeric_batches:
                imports += (
                    'from moxie.calibration import CalibratedNumericClassifierCV\n'
                    'from moxie.naive_bayes import NumericDomain\n'
                )
            if name == 'text_pipeline':
                imports += (
                    'from moxie.pipeline import make_pipeline\n'
                    'from moxie.feature_extraction.text import CountVectorizer, TfidfTransformer\n'
                )
            if name == 'integral_labels':
                imports += INTEGRAL_LABEL_IMPORTS
            if name == 'unscored_classifier':
                imports += UNSCORED_CLASSIFIER_FIXTURE
            if name == 'neighbors_classifier':
                imports += NEIGHBORS_IMPORTS
            if name == 'tree_classifier':
                imports += TREE_IMPORTS
            result = run_batch(name, preamble + imports, cases[start:stop], source[start:stop])
            log.write(result.stdout + result.stderr)
            if result.returncode:
                print(result.stdout[-3000:], result.stderr[-4000:])
                raise RuntimeError(f'native parity failed in {name}; see builds/parity/native.log')
            batch_counts[name] = stop - start
            start = stop
    manifest = {'reference_revision': REVISION, 'support_sklearn_version': sklearn.__version__, 'python': platform.python_version(), 'numpy': np.__version__, 'seed':731, 'cases':len(cases), 'tolerances':{'float64':2e-9,'float32_graph':3e-5,'float32_gaussian':5e-5,'near_tie_float64':1e-14,'near_tie_float32':3e-7}, 'threads':{key:os.environ.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}, 'k_best':'input-order tie breaking; Float32 k-best oracle fixtures use var_smoothing=.05 to avoid saturated boundary ties', 'flags':['-O3','--fp-mode=contract=off'], 'source_hashes':{str(p.relative_to(REFERENCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [REFERENCE/'sklearn/semi_supervised/_label_propagation.py',REFERENCE/'sklearn/semi_supervised/_self_training.py',REFERENCE/'sklearn/naive_bayes.py',REFERENCE/'sklearn/metrics/_classification.py']}}
    logistic_paths = [logistic_oracle[name] for name in ('LOSS', 'LOGISTIC', 'NEWTON')]
    manifest['source_hashes'].update(logistic_oracle['verify_reference'](logistic_paths))
    calibration_path = 'sklearn/calibration.py'
    manifest['source_hashes'][calibration_path] = hashlib.sha256(
        (REFERENCE / calibration_path).read_bytes()).hexdigest()
    manifest['source_hashes'].update(svc_hashes)
    manifest['source_hashes'].update(routing_hashes)
    manifest['source_hashes'].update(lda_oracle['hashes'])
    manifest['tolerances']['numeric_adapter_lda_probability'] = LDA_PROBABILITY_TOLERANCE
    manifest['tolerances']['numeric_adapter_bernoulli_probability'] = BERNOULLI_PROBABILITY_TOLERANCE
    manifest['calibrated_svc_seed'] = CALIBRATED_SVC_SEED
    manifest['tolerances']['calibrated_svc'] = CALIBRATED_SVC_TOLERANCE
    manifest['calibrated_numeric_seed'] = CALIBRATED_NUMERIC_SEED
    manifest['tolerances']['calibrated_numeric'] = CALIBRATED_NUMERIC_TOLERANCE
    manifest['direct_svc_seed'] = DIRECT_SVC_SEED
    manifest['tolerances']['direct_svc'] = DIRECT_SVC_TOLERANCE
    manifest['logistic_seed'] = LOGISTIC_SEED
    manifest['tolerances']['logistic'] = LOGISTIC_TOLERANCES
    manifest['tolerances']['text_pipeline_tfidf'] = TEXT_WEIGHT_TOLERANCE
    manifest['tolerances']['neighbors_probability'] = NEIGHBORS_PROBABILITY_TOLERANCE
    manifest['release_highlight_seed'] = RELEASE_HIGHLIGHT_SEED
    manifest['batches'] = batch_counts
    if named_inputs:
        manifest['pandas'] = pandas.__version__
        manifest['source_hashes'][validation_path] = hashlib.sha256(
            pinned_source(validation_path).read_bytes()).hexdigest()
    for path in (IRIS_DATA, RELEASE_HIGHLIGHT, NEWSGROUPS_GALLERY, TEXT_SOURCE, NEIGHBORS_CLASSIFICATION, NEIGHBORS_BASE):
        manifest['source_hashes'][path] = hashlib.sha256((REFERENCE / path).read_bytes()).hexdigest()
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'PASS {len(cases)} sklearn oracle cases; evidence in builds/parity')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--named-inputs', action='store_true',
                       help='also compare named semi-supervised inputs using pandas')
    scope.add_argument('--integral-labels', action='store_true',
                       help='compare only typed integral-label self-training pipelines')
    scope.add_argument('--unscored-classifier', action='store_true',
                       help='compare self-training models with unscored and probability-only bases')
    scope.add_argument('--neighbors-classifier', action='store_true',
                       help='compare the single-output KNN self-training pipeline')
    scope.add_argument('--tree-classifier', action='store_true',
                       help='compare decision tree self-training with sentinel and tagged labels')
    scope.add_argument('--boolean-labels', action='store_true',
                       help='compare Boolean-label GaussianNB, LDA and logistic self-training pipelines')
    scope.add_argument('--svc-probability-availability', action='store_true',
                       help='compare probability availability for self-training SVC pipelines')
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            main(named_inputs=args.named_inputs, integral_labels=args.integral_labels,
                 unscored_classifier=args.unscored_classifier,
                 neighbors_classifier=args.neighbors_classifier,
                 tree_classifier=args.tree_classifier, boolean_labels=args.boolean_labels,
                 svc_probability_availability=args.svc_probability_availability)
        except subprocess.CalledProcessError as error:
            (OUT / "compiler.log").write_text((error.stdout or "") + (error.stderr or ""))
            print((error.stderr or "")[:5000])
            raise
