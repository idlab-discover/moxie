"""Compare native wrapper predictions with the recorded sklearn source."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT.parent / 'scikit-learn'
REVISION = '4358542a1bd39af2e7e1cbace8b9fed067473c5b'

def oracle(named=False, persistence=False, string_labels=False, chain_string_labels=False,
           nested_fit_metadata=False, fit_params=False, partial_fit_params=False,
           probability_availability=False, boolean_targets=False, strided_responses=False,
           strided_fit_weights=False, int32_chain_cv=False, chain_cv_warnings=False,
           shuffled_chain_cv=False, configuration=False):
    import numpy as np
    import sklearn.multioutput
    from sklearn import config_context
    from sklearn.linear_model import _logistic, _ridge
    from sklearn.model_selection import _split, _validation
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline, __file__ as pipeline_source
    from sklearn.naive_bayes import __file__ as naive_bayes_source
    from sklearn.neural_network import _multilayer_perceptron
    from sklearn.neighbors import _classification
    from sklearn.tree import _classes
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.dummy import DummyRegressor, __file__ as dummy_source
    from sklearn.discriminant_analysis import __file__ as lda_source
    from sklearn.svm import _base as svm_base, _classes as svm_classes
    from sklearn.utils import _metadata_requests, _response, _tags, metadata_routing
    from sklearn.utils import validation as utils_validation
    path = REFERENCE / 'sklearn/multioutput.py'
    for relative, source in [
        ('sklearn/multioutput.py', path),
        ('sklearn/pipeline.py', Path(pipeline_source)),
        ('sklearn/linear_model/_logistic.py', Path(_logistic.__file__)),
        ('sklearn/linear_model/_ridge.py', Path(_ridge.__file__)),
        ('sklearn/model_selection/_split.py', Path(_split.__file__)),
        ('sklearn/model_selection/_validation.py', Path(_validation.__file__)),
        ('sklearn/naive_bayes.py', Path(naive_bayes_source)),
        ('sklearn/neural_network/_multilayer_perceptron.py', Path(_multilayer_perceptron.__file__)),
        ('sklearn/discriminant_analysis.py', Path(lda_source)),
        ('sklearn/dummy.py', Path(dummy_source)),
        ('sklearn/neighbors/_classification.py', Path(_classification.__file__)),
        ('sklearn/tree/_classes.py', Path(_classes.__file__)),
        ('sklearn/svm/_classes.py', Path(svm_classes.__file__)),
        ('sklearn/svm/_base.py', Path(svm_base.__file__)),
        ('sklearn/utils/validation.py', Path(utils_validation.__file__)),
        ('sklearn/utils/_metadata_requests.py', Path(_metadata_requests.__file__)),
        ('sklearn/utils/_response.py', Path(_response.__file__)),
        ('sklearn/utils/_tags.py', Path(_tags.__file__)),
        ('sklearn/utils/metadata_routing.py', Path(metadata_routing.__file__)),
    ]:
        expected = subprocess.check_output(['git', '-C', str(REFERENCE), 'show', f'{REVISION}:{relative}'])
        if source.read_bytes() != expected:
            raise RuntimeError(f'Reference {source} differs from the recorded revision')
    spec = importlib.util.spec_from_file_location('sklearn.multioutput', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if configuration:
        X = np.arange(6, dtype=float).reshape(-1, 1)
        labels = (np.arange(6)[:, None] + np.arange(2)) % 2
        y = labels.astype(float)
        independent = [
            (module.MultiOutputRegressor(KNeighborsRegressor(n_neighbors=1)), y),
            (module.MultiOutputClassifier(KNeighborsClassifier(n_neighbors=1)), labels),
        ]
        for estimator, target in independent:
            estimator.fit(X, target).set_params(n_jobs=0)
            for operation, args in [(estimator.predict, (X,)), (estimator.score, (X, target))]:
                try:
                    operation(*args)
                except ValueError as error:
                    assert 'n_jobs == 0' in str(error), error
                else:
                    raise AssertionError('Expected n_jobs=0 to raise')
        assert len(independent[1][0].predict_proba(X)) == 2
        from sklearn.base import clone

        regressor = module.RegressorChain(KNeighborsRegressor(n_neighbors=1)).fit(X, y)
        regressor.set_params(
            estimator=KNeighborsRegressor(n_neighbors=1), order=[1, 0],
            random_state=7, cv=KFold(2),
        )
        assert regressor.order_.tolist() == [0, 1]
        assert regressor.get_params()['random_state'] == 7
        assert regressor.get_params()['cv'].n_splits == 2
        fresh = clone(regressor).fit(X, y)
        regression_order = list(fresh.order_)
        fresh.set_params(order=None, random_state=None, cv=None).fit(X, y)
        classifier = module.ClassifierChain(KNeighborsClassifier(n_neighbors=1), verbose=True)
        classifier.set_params(verbose=False).fit(X, labels)
        classifier.set_params(order=[1, 0], chain_method='predict_proba', cv=KFold(2))
        assert classifier.order_.tolist() == [0, 1]
        assert classifier.chain_method_ == 'predict'
        classifier.fit(X, labels)
        print(json.dumps([
            'jobs_zero predict_and_score_reject_probabilities_available',
            f'regression_order {regression_order[0]} {regression_order[1]}',
            f'reset_order {fresh.order_[0]} {fresh.order_[1]}',
            f'classification_order {classifier.order_[0]} {classifier.order_[1]}',
            f'classification_method {classifier.chain_method_}',
        ]))
        return
    if shuffled_chain_cv:
        rows = np.arange(12)
        links = np.arange(1, 4)
        X = (10 * (1 << rows)).astype(np.float64).reshape(-1, 1)
        y = ((rows[:, None] * links) % 13) / 16
        labels = (rows[:, None] // links) % 2
        np.random.seed(37)
        reg = module.RegressorChain(
            KNeighborsRegressor(n_neighbors=1), order='random', cv=KFold(3, shuffle=True),
        )
        clf = module.ClassifierChain(
            KNeighborsClassifier(n_neighbors=1), order='random',
            cv=StratifiedKFold(3, shuffle=True), chain_method='predict_proba',
        )
        result = {}
        for _ in range(2):
            for key, chain, target in [('regression', reg, y), ('classification', clf, labels)]:
                chain.fit(X, target)
                result.setdefault(f'{key}_order', []).extend(chain.order_.tolist())
                for estimator in chain.estimators_:
                    result.setdefault(f'{key}_training', []).extend(estimator._fit_X.ravel().tolist())
                result.setdefault(f'{key}_predictions', []).extend(chain.predict(X).ravel().tolist())
        result['remaining_stream'] = np.random.permutation(12).tolist()
        print(json.dumps(result))
        return
    if int32_chain_cv:
        X = np.arange(8, dtype=np.float64).reshape(-1, 1)
        query = np.array([0.25, 2.75, 4.25, 6.75]).reshape(-1, 1)
        y = np.array([[5, 20], [-3, 27], [2, 23], [-4, 25],
                      [6, 15], [-8, 17], [3, 16], [1, 19]], dtype=np.int32)
        labels = np.array([[1, 0], [0, 0], [0, 0], [1, 0],
                           [1, 1], [1, 1], [0, 1], [1, 1]], dtype=np.int32)
        reg = module.RegressorChain(KNeighborsRegressor(n_neighbors=1), order=[1, 0], cv=2)
        clf = module.ClassifierChain(
            KNeighborsClassifier(n_neighbors=1), order=[1, 0], cv=2,
            chain_method='predict_proba',
        )
        reg.fit(X, y)
        clf.fit(X, labels)
        print(json.dumps({
            'reg_predictions': reg.predict(query).ravel().tolist(),
            'reg_training_features': reg.estimators_[1]._fit_X.ravel().tolist(),
            'clf_predictions': clf.predict(query).ravel().tolist(),
            'clf_probabilities': clf.predict_proba(query).ravel().tolist(),
            'clf_training_features': clf.estimators_[1]._fit_X.ravel().tolist(),
        }))
        return
    if strided_fit_weights:
        from sklearn.linear_model import Ridge, RidgeClassifier

        X = np.arange(6, dtype=np.float32).reshape(-1, 1)
        y = np.array([[0, 0], [2, 1], [1, 0], [3, 3], [4, 2], [3, 6]], dtype=np.float32)
        labels = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0, 1], [1, 1]])
        storage = np.zeros(20)
        stepped = storage[3:15:2]
        reversed_weights = storage[12:0:-2]
        stepped[:] = reversed_weights[:] = [1, 4, 2, 8, 3, 6]
        regression = module.MultiOutputRegressor(Ridge(alpha=0.5))
        regression_chain = module.RegressorChain(Ridge(alpha=0.5), order=[1, 0])
        classifier = module.MultiOutputClassifier(RidgeClassifier(alpha=0.5))
        with config_context(enable_metadata_routing=True):
            classification_chain = module.ClassifierChain(
                RidgeClassifier(alpha=0.5).set_fit_request(sample_weight=True),
                order=[1, 0], chain_method='decision_function',
            )
            classification_chain.fit(X, labels, sample_weight=reversed_weights)
        print(json.dumps({
            'independent_regression': regression.fit(X, y, sample_weight=stepped).predict(X).ravel().tolist(),
            'chain_regression': regression_chain.fit(X, y, sample_weight=reversed_weights).predict(X).ravel().tolist(),
            'independent_labels': classifier.fit(X, labels, sample_weight=stepped).predict(X).ravel().tolist(),
            'chain_decisions': classification_chain.decision_function(X).ravel().tolist(),
        }))
        return
    if strided_responses:
        from sklearn.base import BaseEstimator, ClassifierMixin

        class StridedNearest(ClassifierMixin, BaseEstimator):
            def fit(self, X, y):
                self.X_ = X.copy()
                self.y_ = y.copy()
                self.classes_ = np.unique(y)
                return self

            def predict(self, X):
                distances = ((X[:, None, :] - self.X_[None, :, :]) ** 2).sum(axis=2)
                return self.y_[distances.argmin(axis=1)]

            def predict_proba(self, X):
                positive = 0.25 + 0.5 * self.predict(X).astype(np.float32)
                result = np.zeros((len(X), 4), dtype=np.float32)[::-1, 3::-2]
                result[:, 0] = 1 - positive
                result[:, 1] = positive
                return result

            def predict_log_proba(self, X):
                return np.log(self.predict_proba(X))

            def decision_function(self, X):
                result = np.zeros(2 * len(X), dtype=np.float32)[::-2]
                result[:] = 2 * self.predict(X) - 1
                return result

        X = np.arange(0., 40., 10.).reshape(-1, 1)
        y = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        independent = module.MultiOutputClassifier(StridedNearest()).fit(X, y)
        expected = {
            'independent_probabilities': np.stack(independent.predict_proba(X)).ravel().tolist(),
        }
        for method in ('predict', 'predict_proba', 'predict_log_proba', 'decision_function'):
            chain = module.ClassifierChain(
                StridedNearest(), order=[1, 0], chain_method=method,
            ).fit(X, y)
            expected[f'{method}_probabilities'] = chain.predict_proba(X).ravel().tolist()
            expected[f'{method}_decisions'] = chain.decision_function(X).ravel().tolist()
        chain = module.ClassifierChain(
            StridedNearest(), order=[1, 0], chain_method='decision_function',
            cv=StratifiedKFold(2),
        ).fit(X, y)
        expected['cv_decision_features'] = chain.estimators_[1].X_[:, 1].tolist()
        print(json.dumps(expected))
        return
    if chain_cv_warnings:
        import warnings
        from sklearn.naive_bayes import GaussianNB

        X = np.arange(8, dtype=np.float64).reshape(-1, 1)
        y = np.column_stack((X[:, 0] != 0, X[:, 0] >= 4)).astype(np.int64)
        result = []
        for key, cv in [('integer', 2), ('stratified', StratifiedKFold(2)), ('plain', KFold(2))]:
            chain = module.ClassifierChain(GaussianNB(), chain_method='predict_proba', cv=cv)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                chain.fit(X, y)
            result.extend(f'{key} {warning.category.__name__} {warning.message}' for warning in caught)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            module.RegressorChain(DummyRegressor(), cv=StratifiedKFold(2)).fit(X, y.astype(np.float64))
        result.extend(f'regression {warning.category.__name__} {warning.message}' for warning in caught)
        print(json.dumps(result))
        return
    if boolean_targets:
        from sklearn.naive_bayes import GaussianNB

        X = np.arange(8, dtype=np.float64).reshape(-1, 1)
        y = np.column_stack((X[:, 0] >= 4, X[:, 0] % 2 == 0))
        component = GaussianNB()
        independent = module.MultiOutputClassifier(component).fit(X, y)
        chain = module.ClassifierChain(
            component, order=[1, 0], chain_method='predict_proba', cv=2,
        ).fit(X, y)
        result = {
            'independent_labels': independent.predict(X).ravel().tolist(),
            'independent_second_classes': independent.classes_[1].tolist(),
            'independent_second_proba': independent.predict_proba(X)[1].ravel().tolist(),
            'independent_score': [independent.score(X, y)],
            'chain_labels': chain.predict(X).ravel().tolist(),
            'chain_proba': chain.predict_proba(X).ravel().tolist(),
            'chain_score': [chain.score(X, y)],
        }
        y[:, 1] = X[:, 0] != 0
        chain.set_params(cv=KFold(2)).fit(X, y)
        result.update(
            rare_chain_labels=chain.predict(X).ravel().tolist(),
            rare_chain_proba=chain.predict_proba(X).ravel().tolist(),
            rare_chain_first_classes=chain.classes_[0].tolist(),
        )
        print(json.dumps(result))
        return
    if probability_availability:
        from sklearn.base import clone
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        X = np.arange(8, dtype=float).reshape(-1, 1)
        y = np.array([[0, 0], [0, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1]])
        options = dict(kernel='linear', probability=False, random_state=4)
        model = module.MultiOutputClassifier(SVC(**options))
        chain = module.ClassifierChain(SVC(**options),
                                       chain_method=['predict_log_proba', 'predict_proba', 'predict'])
        result = {}

        def report(key, estimator):
            result[key] = [int(hasattr(estimator, 'predict_proba'))]

        report('independent_unfitted_disabled', model)
        report('chain_unfitted_disabled', chain)
        model.fit(X, y)
        chain.fit(X, y)
        report('independent_fitted_disabled', model)
        report('chain_fitted_disabled', chain)
        result['chain_decisions'] = chain.decision_function(X).ravel().tolist()
        result['disabled_falls_back'] = [int(chain.chain_method_ == 'predict')]
        result['fallback_labels'] = chain.predict(X).ravel().tolist()
        required = module.ClassifierChain(SVC(**options), chain_method='predict_proba')
        try:
            required.fit(X, y)
        except AttributeError:
            result['disabled_required_rejected'] = [1]

        model.estimator.set_params(probability=True)
        chain.estimator.set_params(probability=True)
        report('independent_still_fitted_disabled', model)
        report('chain_configured_enabled', chain)
        report('independent_unfitted_enabled', clone(model))
        model.fit(X, y)
        chain.fit(X, y)
        report('independent_fitted_enabled', model)
        report('chain_fitted_enabled', chain)
        result['enabled_selects_log_proba'] = [int(chain.chain_method_ == 'predict_log_proba')]
        pipeline = make_pipeline(StandardScaler(), clone(chain)).fit(X, y)
        result['pipeline_log_probabilities'] = pipeline.predict_log_proba(X).ravel().tolist()
        result['pipeline_decisions'] = pipeline.decision_function(X).ravel().tolist()
        model.estimator.set_params(probability=False)
        chain.estimator.set_params(probability=False)
        report('independent_uses_fitted_links', model)
        report('chain_uses_fitted_links', chain)
        model.estimators_[1].set_params(probability=False)
        chain.estimators_[1].set_params(probability=False)
        report('independent_requires_every_link', model)
        report('chain_requires_every_link', chain)
        print(json.dumps(result))
        return
    X = np.arange(4, dtype=float).reshape(-1, 1)
    y = np.column_stack([np.arange(4)*10, 3-np.arange(4)]).astype(float)
    labels = np.column_stack([np.arange(4)%2, (np.arange(4)//2)%2])
    query = np.array([[0.4], [1.7], [2.6]])
    if partial_fit_params:
        from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
        from sklearn.exceptions import UnsetMetadataPassedError

        class BatchRecorder(BaseEstimator):
            def fit(self, X, y):
                return self.partial_fit(X, y)

            def partial_fit(self, X, y, *, rows=(0,), last=False):
                self.selected_ = y[rows[-1 if last else 0]]
                self.updates_ = getattr(self, 'updates_', 0) + 1
                return self

            def predict(self, X):
                return np.full(len(X), self.selected_)

        class Regressor(RegressorMixin, BatchRecorder):
            pass

        class Classifier(ClassifierMixin, BatchRecorder):
            def partial_fit(self, X, y, classes=None, *, rows=(0,), last=False):
                if classes is not None:
                    self.classes_ = classes.copy()
                return super().partial_fit(X, y, rows=rows, last=last)

        class IncrementalParent:
            def __init__(self, child):
                self.child = child

            def get_metadata_routing(self):
                return metadata_routing.MetadataRouter(owner=type(self).__name__).add(
                    child=self.child,
                    method_mapping=metadata_routing.MethodMapping().add(
                        caller='partial_fit', callee='partial_fit',
                    ),
                )

            def partial_fit(self, X, y, *, classes=None, **metadata):
                routed = metadata_routing.process_routing(self, 'partial_fit', **metadata)
                if classes is not None:
                    self.child.partial_fit(X, y, classes=classes, **routed.child.partial_fit)
                else:
                    self.child.partial_fit(X, y, **routed.child.partial_fit)

        i = np.arange(3)
        X = i.reshape(-1, 1).astype(float)
        labels = np.column_stack([10 + i, 20 + i])
        y = labels.astype(float)
        classes = [np.array([12, 11, 10, 13]), np.array([22, 21, 20, 23])]
        result = {}
        with config_context(enable_metadata_routing=True):
            regressor = module.MultiOutputRegressor(
                Regressor().set_partial_fit_request(rows=True, last=True),
            )
            classifier = module.MultiOutputClassifier(
                Classifier().set_partial_fit_request(rows=True, last=True),
            )
            regressor.partial_fit(X, y, rows=[1, 2], last=True)
            result['reg_first'] = regressor.predict(X).ravel().tolist()
            regressor.partial_fit(X, y, rows=[1, 2], last=False)
            result['reg_next'] = regressor.predict(X).ravel().tolist()
            regressor.partial_fit(X, y)
            result['reg_plain'] = regressor.predict(X).ravel().tolist()
            classifier.partial_fit(X, labels, classes=classes, rows=[1, 2], last=True)
            result['clf_first'] = classifier.predict(X).ravel().tolist()
            classifier.partial_fit(X, labels, rows=[1, 2], last=False)
            result['clf_next'] = classifier.predict(X).ravel().tolist()
            result['clf_classes_0'] = classifier.estimators_[0].classes_.tolist()
            result['clf_classes_1'] = classifier.estimators_[1].classes_.tolist()

            with np.testing.assert_raises(UnsetMetadataPassedError):
                module.MultiOutputRegressor(Regressor()).partial_fit(X, y, rows=[2])
            regressor = module.MultiOutputRegressor(
                Regressor().set_partial_fit_request(rows='batch_rows', last=True),
            )
            regressor.partial_fit(X, y, batch_rows=[1, 2], last=True)
            result['routed_reg_first'] = regressor.predict(X).ravel().tolist()
            with np.testing.assert_raises(TypeError):
                regressor.partial_fit(X, y, batch_rows=[0], extra=[2])
            result['routed_reg_after_rejection'] = regressor.predict(X).ravel().tolist()
            regressor.partial_fit(X, y, batch_rows=[1, 2], last=False)
            result['routed_reg_next'] = regressor.predict(X).ravel().tolist()
            regressor.partial_fit(X, y)
            result['routed_reg_defaults'] = regressor.predict(X).ravel().tolist()

            classifier = module.MultiOutputClassifier(
                Classifier().set_partial_fit_request(rows='batch_rows', last=True),
            )
            classifier.partial_fit(X, labels, classes=classes, batch_rows=[1, 2], last=True)
            result['routed_clf_first'] = classifier.predict(X).ravel().tolist()
            classifier.partial_fit(X, labels, batch_rows=[1, 2], last=False)
            result['routed_clf_next'] = classifier.predict(X).ravel().tolist()
            result['routed_clf_classes_0'] = classifier.estimators_[0].classes_.tolist()
            result['routed_clf_classes_1'] = classifier.estimators_[1].classes_.tolist()

            for name, child, target, class_vectors in [
                ('reg', module.MultiOutputRegressor(
                    Regressor().set_partial_fit_request(rows='batch_rows', last=True),
                ), y, None),
                ('clf', module.MultiOutputClassifier(
                    Classifier().set_partial_fit_request(rows='batch_rows', last=True),
                ), labels, classes),
            ]:
                parent = IncrementalParent(child)
                parent.partial_fit(X, target, classes=class_vectors, batch_rows=[1, 2], last=True)
                result[f'parent_{name}_first'] = child.predict(X).ravel().tolist()
                with np.testing.assert_raises(TypeError):
                    parent.partial_fit(X, target, extra=False)
                parent.partial_fit(X, target, batch_rows=[1, 2], last=False)
                result[f'parent_{name}_next'] = child.predict(X).ravel().tolist()
                if class_vectors is not None:
                    for idx, estimator in enumerate(child.estimators_):
                        result[f'parent_clf_classes_{idx}'] = estimator.classes_.tolist()
        print(json.dumps(result))
        return
    if fit_params:
        from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone

        class SelectRow(BaseEstimator):
            def fit(self, X, y, *, rows=(0,), last=False):
                self.selected_ = y[rows[-1 if last else 0]]
                if self.selected_ < 0:
                    raise ValueError('negative selected target')
                self.classes_ = np.unique(y)
                if X.shape[1] > 1:
                    self.first_prefix_ = X[0, 1]
                return self

            def predict(self, X):
                return np.full(len(X), self.selected_)

        class Classifier(ClassifierMixin, SelectRow):
            pass

        class Regressor(RegressorMixin, SelectRow):
            pass

        i = np.arange(3)
        X = i.reshape(-1, 1).astype(float)
        y = np.column_stack([10 + i, 20 + i]).astype(float)
        labels = np.column_stack([i, 2 - i])
        rows = [1, 2]
        with config_context(enable_metadata_routing=False):
            regressor = module.MultiOutputRegressor(Regressor()).fit(X, y, rows=rows, last=True)
            regressor_predictions = regressor.predict(X)
            y[2, 1] = -1
            regressor.fit(X, y)
            classifier = module.MultiOutputClassifier(Classifier()).fit(X, labels, rows=rows, last=True)
            classifier_predictions = classifier.predict(X)
            classifier.fit(X, labels, rows=rows, last=False)
            y[2, 1] = 22
            order = [1, 0]
            reg_chain = module.RegressorChain(Regressor(), cv=KFold(3), order=order)
            reg_chain.fit(X, y, rows=rows, last=True)
            chain_predictions = reg_chain.predict(X)
            reg_cv_prefix = reg_chain.estimators_[1].first_prefix_
            y[2, 0] = -1
            reg_chain.fit(X, y)

        labels = np.column_stack([i % 2, 1 - i % 2])
        with config_context(enable_metadata_routing=True):
            component = Classifier().set_fit_request(rows=True, last=True)
            cls_chain = module.ClassifierChain(component, order=order)
            cls_chain.fit(X, labels, rows=rows, last=True)
            cls_cv = module.ClassifierChain(component, cv=KFold(3), order=order)
            cls_cv.fit(X, labels, rows=rows, last=True)

            y[2, 0] = 12
            metadata = {'selected_rows': rows, 'last': True}
            reg_component = Regressor().set_fit_request(rows='selected_rows', last=True)
            cls_component = Classifier().set_fit_request(rows='selected_rows', last=True)
            routed_reg = module.MultiOutputRegressor(reg_component).fit(X, y, **metadata)
            routed_cls = module.MultiOutputClassifier(cls_component).fit(X, labels, **metadata)
            routed_clone = clone(routed_cls).fit(X, labels, **metadata)
            routed_reg_chain = module.RegressorChain(reg_component, cv=KFold(3), order=order)
            routed_reg_chain.fit(X, y, **metadata)
            routed_cls_chain = module.ClassifierChain(cls_component, cv=KFold(3), order=order)
            routed_cls_chain.fit(X, labels, **metadata)

            parent_reg = make_pipeline('passthrough', clone(routed_reg)).fit(X, y, **metadata)
            parent_cls = make_pipeline('passthrough', clone(routed_cls)).fit(X, labels, **metadata)
            parent_reg_chain = make_pipeline('passthrough', clone(routed_reg_chain))
            parent_reg_chain.fit(X, y, **metadata)
            parent_cls_chain = make_pipeline('passthrough', clone(routed_cls_chain))
            parent_cls_chain.fit(X, labels, **metadata)
        print(json.dumps({
            'regressor': regressor_predictions.ravel().tolist(),
            'regressor_default': regressor.predict(X).ravel().tolist(),
            'classifier': classifier_predictions.ravel().tolist(),
            'classifier_refit': classifier.predict(X).ravel().tolist(),
            'regressor_chain': chain_predictions.ravel().tolist(),
            'regressor_chain_cv_prefix': [float(reg_cv_prefix)],
            'regressor_chain_default': reg_chain.predict(X).ravel().tolist(),
            'classifier_chain': cls_chain.predict(X).ravel().tolist(),
            'classifier_chain_teacher_prefix': [float(cls_chain.estimators_[1].first_prefix_)],
            'classifier_chain_cv': cls_cv.predict(X).ravel().tolist(),
            'classifier_chain_cv_prefix': [float(cls_cv.estimators_[1].first_prefix_)],
            'routed_regressor': routed_reg.predict(X).ravel().tolist(),
            'routed_classifier': routed_cls.predict(X).ravel().tolist(),
            'routed_clone': routed_clone.predict(X).ravel().tolist(),
            'routed_regressor_chain': routed_reg_chain.predict(X).ravel().tolist(),
            'routed_regressor_chain_cv_prefix': [float(routed_reg_chain.estimators_[1].first_prefix_)],
            'routed_classifier_chain': routed_cls_chain.predict(X).ravel().tolist(),
            'routed_classifier_chain_cv_prefix': [float(routed_cls_chain.estimators_[1].first_prefix_)],
            'parent_regressor': parent_reg.predict(X).ravel().tolist(),
            'parent_classifier': parent_cls.predict(X).ravel().tolist(),
            'parent_regressor_chain': parent_reg_chain.predict(X).ravel().tolist(),
            'parent_regressor_chain_cv_prefix': [float(parent_reg_chain[-1].estimators_[1].first_prefix_)],
            'parent_classifier_chain': parent_cls_chain.predict(X).ravel().tolist(),
            'parent_classifier_chain_cv_prefix': [float(parent_cls_chain[-1].estimators_[1].first_prefix_)],
        }))
        return
    if nested_fit_metadata:
        from sklearn.linear_model import Ridge, RidgeClassifier, _ridge
        from sklearn.naive_bayes import GaussianNB
        from sklearn.preprocessing import StandardScaler, _data

        for relative, source in [
            ('sklearn/linear_model/_ridge.py', _ridge.__file__),
            ('sklearn/preprocessing/_data.py', _data.__file__),
        ]:
            expected = subprocess.check_output(['git', '-C', str(REFERENCE), 'show', f'{REVISION}:{relative}'])
            if Path(source).read_bytes() != expected:
                raise RuntimeError(f'Reference {source} differs from the recorded revision')
        i = np.arange(8)
        X = np.column_stack([i, (i * 5) % 7]).astype(float)
        y = np.column_stack([i * i - 3 * i, (i * 11) % 13]).astype(float)
        metadata = {'scale': 1 + i % 3, 'center': 1 + i % 5}
        with config_context(enable_metadata_routing=True):
            component = make_pipeline(
                StandardScaler(with_mean=False).set_fit_request(sample_weight='scale'),
                StandardScaler(with_std=False).set_fit_request(sample_weight='center'),
                Ridge(alpha=0.5, fit_intercept=False),
            )
            model = module.MultiOutputRegressor(component).fit(X, y, **metadata)
            parent = make_pipeline(
                StandardScaler().set_fit_request(sample_weight='outer'),
                module.MultiOutputRegressor(component),
            ).fit(X, y, outer=8 - i, **metadata)
            chain = module.RegressorChain(component, cv=2, order=[1, 0]).fit(X, y, **metadata)
            teacher = module.RegressorChain(component, order=[1, 0]).fit(X, y, **metadata)
            chain_parent = make_pipeline(
                StandardScaler().set_fit_request(sample_weight='outer'),
                module.RegressorChain(component, cv=2, order=[1, 0]),
            ).fit(X, y, outer=8 - i, **metadata)
        result = {
            'DIRECT': model.predict(X).ravel().tolist(),
            'SCALE': model.estimators_[0][0].scale_.tolist(),
            'CENTER': model.estimators_[1][1].mean_.tolist(),
            'PARENT': parent.predict(X).ravel().tolist(),
            'OUTER': parent[0].mean_.tolist(),
            'CHAIN_CV': chain.predict(X).ravel().tolist(),
            'CHAIN_SCALE': chain.estimators_[0][0].scale_.tolist(),
            'CHAIN_CV_CENTER': chain.estimators_[1][1].mean_.tolist(),
            'CHAIN_TEACHER': teacher.predict(X).ravel().tolist(),
            'CHAIN_PARENT': chain_parent.predict(X).ravel().tolist(),
            'CHAIN_OUTER': chain_parent[0].mean_.tolist(),
        }
        i = np.arange(12)
        X = np.column_stack([i % 4 + i % 2, (i * 7) % 13]).astype(float)
        y = np.column_stack([np.where(i % 2 == 0, -2, 7), 10 + i % 3])
        metadata = {'scale': 1 + i % 3, 'train': (1 + i % 5) / 2}
        with config_context(enable_metadata_routing=True):
            component = make_pipeline(
                StandardScaler().set_fit_request(sample_weight='scale'),
                GaussianNB().set_fit_request(sample_weight='train'),
            )
            classifier = module.MultiOutputClassifier(component).fit(X, y, **metadata)
            parent = make_pipeline(
                StandardScaler().set_fit_request(sample_weight='outer'),
                module.MultiOutputClassifier(component),
            ).fit(X, y, outer=12 - i, **metadata)
        probabilities = classifier.predict_proba(X)
        result.update({
            'CLASS_LABELS': classifier.predict(X).ravel().tolist(),
            'CLASS_PROBA_0': probabilities[0].ravel().tolist(),
            'CLASS_PROBA_1': probabilities[1].ravel().tolist(),
            'CLASS_SCALE': classifier.estimators_[0][0].mean_.tolist(),
            'CLASS_TRAIN_0': classifier.estimators_[0][1].class_count_.tolist(),
            'CLASS_TRAIN_1': classifier.estimators_[1][1].class_count_.tolist(),
            'CLASS_PARENT_LABELS': parent.predict(X).ravel().tolist(),
            'CLASS_PARENT_PROBA': parent.predict_proba(X)[1].ravel().tolist(),
            'CLASS_OUTER': parent[0].mean_.tolist(),
        })
        y[:, 1] = np.where(i % 3 == 0, -3, 5)
        with config_context(enable_metadata_routing=True):
            chain = module.ClassifierChain(
                component, cv=3, order=[1, 0], chain_method='predict_proba',
            ).fit(X, y, **metadata)
            teacher = module.ClassifierChain(component, order=[1, 0]).fit(X, y, **metadata)
            chain_parent = make_pipeline(
                StandardScaler().set_fit_request(sample_weight='outer'),
                module.ClassifierChain(component, cv=3, order=[1, 0], chain_method='predict_proba'),
            ).fit(X, y, outer=12 - i, **metadata)
        result.update({
            'CLASS_CHAIN_CV_LABELS': chain.predict(X).ravel().tolist(),
            'CLASS_CHAIN_CV_PROBA': chain.predict_proba(X).ravel().tolist(),
            'CLASS_CHAIN_CV_MEAN': chain.estimators_[1][0].mean_.tolist(),
            'CLASS_CHAIN_CV_COUNT': chain.estimators_[1][1].class_count_.tolist(),
            'CLASS_CHAIN_TEACHER_LABELS': teacher.predict(X).ravel().tolist(),
            'CLASS_CHAIN_TEACHER_PROBA': teacher.predict_proba(X).ravel().tolist(),
            'CLASS_CHAIN_PARENT_LABELS': chain_parent.predict(X).ravel().tolist(),
            'CLASS_CHAIN_PARENT_PROBA': chain_parent.predict_proba(X).ravel().tolist(),
            'CLASS_CHAIN_OUTER': chain_parent[0].mean_.tolist(),
        })
        i = np.arange(8)
        second = (i * 5) % 7
        X = np.column_stack([i, second]).astype(np.float32)
        y = np.column_stack([i * i - 3 * i, (i * 11) % 13]).astype(np.float32)
        labels = np.column_stack([np.where(i < 4, -2, 7), np.where(second < 3, -3, 5)])
        metadata = {
            'scale': (1 + i % 3).astype(np.float32),
            'center': (1 + i % 5).astype(np.float32),
        }
        with config_context(enable_metadata_routing=True):
            scaling = StandardScaler(with_mean=False).set_fit_request(sample_weight='scale')
            centering = StandardScaler(with_std=False).set_fit_request(sample_weight='center')
            regressor = make_pipeline(scaling, centering, Ridge(alpha=0.5, fit_intercept=False))
            model = module.MultiOutputRegressor(regressor).fit(X, y, **metadata)
            chain = module.RegressorChain(regressor, cv=2, order=[1, 0]).fit(X, y, **metadata)
            parent = make_pipeline(
                StandardScaler().set_fit_request(sample_weight='outer'),
                module.RegressorChain(regressor, cv=2, order=[1, 0]),
            ).fit(X, y, outer=(8 - i).astype(np.float32), **metadata)
            classifier = make_pipeline(scaling, centering, RidgeClassifier(alpha=0.5))
            multi = module.MultiOutputClassifier(classifier).fit(X, labels, **metadata)
            class_chain = module.ClassifierChain(classifier, cv=2, order=[1, 0]).fit(
                X, labels, **metadata,
            )
        result.update({
            'F32_REG': model.predict(X).ravel().tolist(),
            'F32_REG_CHAIN': chain.predict(X).ravel().tolist(),
            'F32_REG_CHAIN_CENTER': chain.estimators_[1][1].mean_.tolist(),
            'F32_REG_PARENT': parent.predict(X).ravel().tolist(),
            'F32_REG_OUTER': parent[0].mean_.tolist(),
            'F32_CLASS_LABELS': multi.predict(X).ravel().tolist(),
            'F32_CLASS_CENTER': multi.estimators_[1][1].mean_.tolist(),
            'F32_CLASS_CHAIN_LABELS': class_chain.predict(X).ravel().tolist(),
            'F32_CLASS_CHAIN_CENTER': class_chain.estimators_[1][1].mean_.tolist(),
        })
        print(json.dumps(result))
        return
    if chain_string_labels:
        from sklearn.naive_bayes import GaussianNB

        X = np.arange(-3., 5.).reshape(-1, 1)
        y = np.array([
            ['écru', 'β'], ['écru', 'α'], ['noir', 'α'], ['écru', 'β'],
            ['noir', 'α'], ['noir', 'β'], ['écru', 'β'], ['noir', 'α'],
        ])
        weights = [1., 2., 3., 1., 1., 2., 1., 4.]
        # sklearn chains use numeric augmentation and prediction buffers.
        domains = [np.unique(column, return_inverse=True) for column in y.T]
        codes = np.column_stack([inverse for _, inverse in domains])
        with config_context(enable_metadata_routing=True):
            component = GaussianNB().set_fit_request(sample_weight=True)
            fit = module.ClassifierChain(component, order=[1, 0]).fit(X, codes, sample_weight=weights)
        cv = module.ClassifierChain(
            GaussianNB(), order=[1, 0], cv=2, chain_method=['decision_function', 'predict_proba'],
        ).fit(X, codes)

        def decoded(model):
            predictions = model.predict(X).astype(np.int64)
            return np.column_stack([
                classes[predictions[:, j]] for j, (classes, _) in enumerate(domains)
            ]).ravel().tolist()

        print(json.dumps({
            'FIT_LABEL': decoded(fit),
            'FIT_PROBA': fit.predict_proba(X).ravel().tolist(),
            'FIT_SCORE': [fit.score(X, codes, sample_weight=weights)],
            'CV_LABEL': decoded(cv),
            'CV_PROBA': cv.predict_proba(X).ravel().tolist(),
            'CV_LOG_PROBA': cv.predict_log_proba(X).ravel().tolist(),
        }))
        return
    if string_labels:
        from sklearn.dummy import DummyClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.svm import SVC

        X = np.array([0., 1., 2., 8., 9., 10.]).reshape(-1, 1)
        y = np.array([
            ['z', 'bleu'], ['a', 'vert'], ['z', 'écru'],
            ['a', 'bleu'], ['a', 'vert'], ['z', 'écru'],
        ])
        model = module.MultiOutputClassifier(DummyClassifier())
        model.fit(X, y, sample_weight=[1., 1., 1., 2., 2., 1.])
        first_X = np.array([0., 2., 8., 10.]).reshape(-1, 1)
        first_y = np.array([['low', 'α'], ['low', 'α'], ['high', 'β'], ['high', 'β']])
        online = module.MultiOutputClassifier(GaussianNB())
        online.partial_fit(
            first_X, first_y, classes=[['low', 'high'], ['β', 'α']], sample_weight=np.ones(4),
        )
        online.partial_fit(np.array([[1.], [9.]]), np.array([['low', 'α'], ['high', 'β']]))
        svm = module.MultiOutputClassifier(SVC(kernel='linear')).fit(first_X, first_y)
        print(json.dumps({
            'SVC': svm.predict(X).ravel().tolist(),
            'LABEL': model.predict(X).ravel().tolist(),
            'CLASS': [label for column in model.classes_ for label in column.tolist()],
            'PROBA': [value for column in model.predict_proba(X) for value in column.ravel().tolist()],
            'SCORE': [model.score(X, y)],
            'ONLINE': online.predict(X).ravel().tolist(),
        }))
        return
    if persistence:
        import warnings
        from sklearn.dummy import DummyClassifier
        from sklearn.model_selection import cross_val_predict

        expected = {}
        for dtype in (np.float64, np.float32):
            model = module.MultiOutputRegressor(DummyRegressor(), n_jobs=2)
            model.fit(X.astype(dtype), y.astype(dtype), sample_weight=np.arange(1, 5))
            model.set_params(estimator__strategy='median', n_jobs=-1)
            expected[np.dtype(dtype).name] = model.predict(query.astype(dtype)).ravel().tolist()
        for dtype, label_dtype in ((np.float64, np.int64), (np.float32, np.float32)):
            targets = np.array([[-3, 20], [-3, 21], [11, 22], [11, 20]], dtype=label_dtype)
            features = X.astype(dtype)
            model = module.MultiOutputClassifier(DummyClassifier(), n_jobs=2)
            model.fit(features, targets, sample_weight=[1.0, 1.0, 2.0, 4.0])
            model.set_params(estimator__strategy='most_frequent', n_jobs=-1)
            expected[f'classifier-{np.dtype(label_dtype).name}'] = [
                *model.predict(features)[0].tolist(), model.score(features, targets),
                *(label for classes in model.classes_ for label in classes.tolist()),
                *(value for proba in model.predict_proba(features) for value in proba[0].tolist()),
            ]
        targets = np.array([['zzz', 'écru'], ['a\0z', 'bleu'], ['zzz', 'vert'], ['a\0z', 'écru']], dtype=object)
        model = module.MultiOutputClassifier(DummyClassifier(), n_jobs=2)
        model.fit(X, targets, sample_weight=[1.0, 1.0, 2.0, 4.0])
        model.set_params(estimator__strategy='most_frequent', n_jobs=-1)
        expected['classifier-string-labels'] = [
            *model.predict(X)[0].tolist(),
            *(label for classes in model.classes_ for label in classes.tolist()),
        ]
        expected['classifier-string-metrics'] = [
            model.score(X, targets),
            *(value for proba in model.predict_proba(X) for value in proba[0].tolist()),
        ]
        class ReversedDummy(DummyClassifier):
            def fit(self, X, y, sample_weight=None):
                super().fit(X, y, sample_weight=sample_weight)
                self.classes_ = self.classes_[::-1]
                self.class_prior_ = self.class_prior_[::-1]
                return self

        order_targets = np.array([[11, 20], [-3, 21], [-3, 22], [-3, 20]])
        ordered = module.MultiOutputClassifier(ReversedDummy()).fit(X, order_targets)
        expected['classifier-component-order'] = [
            *(label for classes in ordered.classes_ for label in classes.tolist()),
            *(value for proba in ordered.predict_proba(X) for value in proba[0].tolist()),
        ]
        chain_X = np.zeros((6, 1))
        chain_targets = np.array([[11, 21], [-3, 20], [-3, 21], [11, 20], [-3, 20], [-3, 20]])
        ordered_chain = module.ClassifierChain(
            ReversedDummy(), order=[1, 0], chain_method='predict_proba', cv=2,
        ).fit(chain_X, chain_targets)
        expected['chain-component-order'] = [
            *(label for classes in ordered_chain.classes_ for label in classes.tolist()),
            *ordered_chain.predict_proba(chain_X)[0].tolist(),
        ]
        complete = cross_val_predict(
            ReversedDummy(), chain_X, [0, 1, 1, 1, 0, 0], cv=KFold(2), method='predict_proba',
        )
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Number of classes in training fold')
            missing = cross_val_predict(
                ReversedDummy(), chain_X, [0, 1, 1, 1, 2, 2], cv=KFold(2), method='predict_proba',
            )
        expected['chain-fold-class-order'] = [*complete[[0, 3], 1].tolist(), *missing[[0, 3], 1].tolist()]
        features = X.astype(np.float32)
        chain = module.RegressorChain(
            DummyRegressor(), order=[1, 0], random_state=17,
            cv=KFold(2, shuffle=True, random_state=4),
        ).fit(features, y)
        chain.set_params(estimator__strategy='median', order='random', cv=2, verbose=True)
        expected['regressor-chain'] = [
            *np.asarray(chain.order_).tolist(), *chain.predict(features)[0].tolist(),
            chain.score(features, y),
        ]
        features = np.arange(6, dtype=np.float32).reshape(-1, 1)
        targets = np.array([[0, 0]] * 2 + [[0, 1]] * 2 + [[1, 1]] * 2)
        chain = module.ClassifierChain(
            DummyClassifier(), order=[1, 0], random_state=17, cv=2,
            chain_method=['decision_function', 'predict_proba'],
        ).fit(features, targets)
        chain.set_params(estimator__strategy='most_frequent', chain_method='predict', order=None, cv=None)
        expected['classifier-chain'] = [
            *np.asarray(chain.order_).tolist(),
            *(label for classes in chain.classes_ for label in classes.tolist()),
            *chain.predict(features)[0].tolist(), *chain.predict_proba(features)[0].tolist(),
            chain.score(features, targets),
        ]
        # Chain augmentation uses numeric codes. Decode each output against
        # its string domain after fitting the pinned sklearn estimator.
        domains = (['a\0z', 'zzz'], ['bleu', 'écru'])
        string_features = features.astype(np.float64)
        string_chain = module.ClassifierChain(
            DummyClassifier(), order=[1, 0], random_state=17, cv=2,
            chain_method=['decision_function', 'predict_proba'],
        ).fit(string_features, targets)
        string_chain.set_params(estimator__strategy='most_frequent', chain_method='predict', order=None)
        prediction = string_chain.predict(string_features)[0].astype(np.int64)
        expected['classifier-chain-string-labels'] = [
            *(domains[j][code] for j, code in enumerate(prediction)),
            *(domains[j][code] for j, classes in zip(string_chain.order_, string_chain.classes_)
              for code in classes),
        ]
        expected['classifier-chain-string-metrics'] = [
            *np.asarray(string_chain.order_).tolist(), *string_chain.predict_proba(string_features)[0].tolist(),
            string_chain.score(string_features, targets),
        ]

        class WidthKFold:
            def __init__(self, folds, seed):
                self.folds = folds
                self.seed = seed

            def get_n_splits(self, features, target=None, groups=None):
                return self.folds + features.shape[1] - 1

            def split(self, features, target=None, groups=None):
                folds = self.get_n_splits(features, target, groups)
                return KFold(folds, shuffle=True, random_state=self.seed).split(features)

        rows = np.arange(6)
        features = rows.astype(float).reshape(-1, 1)
        y = np.column_stack([rows, rows * 10, 5 - rows]).astype(float)
        targets = np.column_stack([rows // 3, rows % 2, rows >= 2])
        reg = module.RegressorChain(
            DummyRegressor(), order=[2, 0, 1], cv=WidthKFold(2, 7),
        ).fit(features, y)
        clf = module.ClassifierChain(
            DummyClassifier(), chain_method='predict_proba', cv=WidthKFold(2, 7),
        ).fit(features, targets)
        reg.set_params(cv=WidthKFold(6, 9))
        clf.set_params(cv=WidthKFold(6, 9))
        expected['regressor-chain-custom'] = [
            *np.asarray(reg.order_).tolist(), *reg.predict(features)[0].tolist(),
            reg.score(features, y),
        ]
        expected['classifier-chain-custom'] = [
            *np.asarray(clf.order_).tolist(), *clf.predict(features)[0].tolist(),
            *clf.predict_proba(features)[0].tolist(), clf.score(features, targets),
        ]
        print(json.dumps(expected))
        return
    expected = {}
    train_features, query_features = X, query
    if named:
        from pandas import DataFrame
        train_features = DataFrame(X, columns=['time'])
        query_features = DataFrame(query, columns=['time'])
    mixed_train = {
        'count': np.array([0, 0, 8, 8], dtype=np.int64),
        'time': X[:, 0],
        'offset': np.full(4, 0.5, dtype=np.float32),
        'flag': np.array([False, True, False, True]),
    }
    mixed_query = {
        'count': np.array([8, 0, 0], dtype=np.int64),
        'time': query[:, 0],
        'offset': np.full(3, 0.5, dtype=np.float32),
        'flag': np.array([False, True, True]),
    }
    if named:
        mixed_X = DataFrame(mixed_train)
        mixed_test = DataFrame(mixed_query)
    else:
        mixed_X = np.column_stack(list(mixed_train.values()))
        mixed_test = np.column_stack(list(mixed_query.values()))
    for name, base, target in [
        ('MultiOutputRegressor', KNeighborsRegressor(n_neighbors=1), y),
        ('RegressorChain', KNeighborsRegressor(n_neighbors=1), y),
        ('MultiOutputClassifier', KNeighborsClassifier(n_neighbors=1), labels),
        ('ClassifierChain', KNeighborsClassifier(n_neighbors=1), labels),
    ]:
        options = {'order': [1, 0]} if name.endswith('Chain') else {}
        model = getattr(module, name)(base, **options)
        tags = _tags.get_tags(model)
        expected[name + 'Tags'] = [
            tags.input_tags.one_d_array, tags.input_tags.two_d_array, tags._skip_test,
            tags.target_tags.required, tags.target_tags.single_output, tags.target_tags.multi_output,
        ]
        model.fit(train_features, target)
        if named:
            assert model.feature_names_in_.tolist() == ['time'], name
            try:
                model.predict(query_features.rename(columns={'time': 'wrong'}))
            except ValueError as error:
                assert 'feature names' in str(error), (name, error)
            else:
                raise AssertionError(f'{name} accepted a renamed feature')
        expected[name] = model.predict(query_features).ravel().tolist()
        if name == 'MultiOutputClassifier':
            for j, probability in enumerate(model.predict_proba(query_features)):
                expected[name + 'Proba' + str(j)] = probability.ravel().tolist()
            changed_labels = labels.copy()
            changed_labels[0] = [1, 1]
            expected[name + 'Score'] = [model.score(train_features, changed_labels)]
        if name == 'MultiOutputRegressor':
            changed = y.copy()
            changed[:, 0] += 1
            expected[name + 'Score'] = [model.score(train_features, changed)]
            expected[name + 'WeightedScore'] = [model.score(train_features, changed, sample_weight=np.arange(1, 5))]
        if name == 'ClassifierChain':
            expected[name + 'Proba'] = model.predict_proba(query_features).ravel().tolist()
            with np.errstate(divide='ignore'):
                expected[name + 'LogProba'] = model.predict_log_proba(query_features).ravel().tolist()
            changed_labels = labels.copy()
            changed_labels[0] = [1, 1]
            expected[name + 'WeightedScore'] = [model.score(train_features, changed_labels, sample_weight=np.arange(1, 5))]
        if name.endswith('Chain'):
            model = getattr(module, name)(base, order=[1, 0], cv=KFold(n_splits=2)).fit(X, target)
            expected[name + 'CV'] = model.predict(query).ravel().tolist()
        mixed = getattr(module, name)(base, **options).fit(mixed_X, target)
        if named:
            assert mixed.feature_names_in_.tolist() == list(mixed_train), name
        expected[name + 'Mixed'] = mixed.predict(mixed_test).ravel().tolist()
        if name == 'MultiOutputClassifier':
            expected[name + 'MixedProba'] = mixed.predict_proba(mixed_test)[1].ravel().tolist()
        if name == 'ClassifierChain':
            expected[name + 'MixedProba'] = mixed.predict_proba(mixed_test).ravel().tolist()
    probability_chain = module.ClassifierChain(KNeighborsClassifier(n_neighbors=1), chain_method='predict_proba').fit(X, labels)
    expected['ClassifierChainProbabilityResponse'] = probability_chain.predict(query).ravel().tolist()
    expected['ClassifierChainProbabilityResponseProba'] = probability_chain.predict_proba(query).ravel().tolist()
    random_chain = module.ClassifierChain(KNeighborsClassifier(n_neighbors=1), order='random', random_state=7).fit(X, labels)
    expected['ClassifierChainRandomOrder'] = random_chain.order_.tolist()
    expected['ClassifierChainRandom'] = random_chain.predict(query).ravel().tolist()
    weighted = module.MultiOutputRegressor(DummyRegressor()).fit(X, y, sample_weight=np.arange(1, 5))
    expected['MultiOutputRegressorWeightedFit'] = weighted.predict(query).ravel().tolist()
    with config_context(enable_metadata_routing=True):
        requested = DummyRegressor().set_fit_request(sample_weight=True)
        for name, model in [
            ('MultiOutputRegressor', module.MultiOutputRegressor(requested)),
            ('RegressorChain', module.RegressorChain(requested, cv=2)),
        ]:
            model.fit(X, y, sample_weight=np.arange(1, 5))
            expected[name + 'RoutedFit'] = model.predict(query).ravel().tolist()
        aliased = DummyRegressor().set_fit_request(sample_weight='training_weights')
        for name, model in [
            ('MultiOutputRegressor', module.MultiOutputRegressor(aliased)),
            ('RegressorChain', module.RegressorChain(aliased, cv=2)),
        ]:
            parent = make_pipeline('passthrough', model).fit(X, y, training_weights=np.arange(1, 5))
            expected[name + 'ParentFit'] = parent.predict(query).ravel().tolist()
    expected.update(chain_streams(module, np, X, train_features))
    expected.update(components(module, np))
    expected.update(weighted_regressor_updates(module, np, named=named))
    expected.update(classifier_components(module, np, named=named))
    print(json.dumps(expected))


def chain_streams(module, np, X, named_X):
    from sklearn.dummy import DummyRegressor
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    y = (np.arange(4)[:, None] + np.arange(4)[None, :]) % 2
    stream = np.random.RandomState(7)
    classifier = module.ClassifierChain(
        KNeighborsClassifier(n_neighbors=1), order='random', random_state=stream, cv=2,
    ).fit(named_X, y)
    regressor = module.RegressorChain(
        KNeighborsRegressor(n_neighbors=1), order='random', random_state=stream, cv=2,
    ).fit(X, y.astype(float))
    weighted = module.RegressorChain(DummyRegressor(), order='random', random_state=stream)
    weighted.fit(named_X, y.astype(float), sample_weight=np.arange(1, 5))
    module.ClassifierChain(KNeighborsClassifier(n_neighbors=1), random_state=stream).fit(X, y)

    state = np.random.get_state()
    try:
        np.random.seed(7)
        default = module.RegressorChain(KNeighborsRegressor(n_neighbors=1), order='random', cv=2)
        default.fit(X, y)
        default.fit(X, y)
    finally:
        np.random.set_state(state)

    return {
        'ClassifierChainStreamOrder': classifier.order_.tolist(),
        'ClassifierChainStreamLabels': classifier.predict(named_X).ravel().tolist(),
        'RegressorChainStreamOrder': regressor.order_.tolist(),
        'RegressorChainStreamPredictions': regressor.predict(X).ravel().tolist(),
        'RegressorChainStreamWeighted': weighted.predict(named_X).ravel().tolist(),
        'ChainStreamNextWord': [int(stream.randint(2**32, dtype=np.uint32))],
        'RegressorChainDefaultStreamOrder': default.order_.tolist(),
    }


def verbose_lines(text):
    """[Chain] progress lines with the elapsed time masked (layout stays exact)."""
    import re
    return [re.sub(r'total=.*$', 'total=<time>', line) for line in text.splitlines() if line.startswith('[Chain]')]


def components(module, np):
    """Production-component scenario mirrored by test_components.mojo."""
    import warnings
    from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
    from sklearn.model_selection import KFold, StratifiedKFold
    i = np.arange(12)
    X = np.array([[((r * (j + 3) + 2 * j) % 7) - 3.0 + 0.1 * r for j in range(3)] for r in i])
    Y = np.column_stack([0.5 * (i % 3) + X @ np.array([k + 1 - j for j in range(3)], dtype=float) for k in range(3)])
    binary = np.column_stack([(X[:, 0] + X[:, 1] > 0), i % 2, X[:, 2] > X[:, 0]]).astype(np.int64)
    multiclass = np.column_stack([binary[:, 0], i % 2, i % 3]).astype(np.int64)
    w = (i % 4 + 1).astype(float)
    out = {}
    regressor = module.MultiOutputRegressor(Ridge(alpha=0.5), n_jobs=2).fit(X, Y)
    out['ComponentsRidge'] = regressor.predict(X).ravel().tolist()
    out['ComponentsRidgeScore'] = [regressor.score(X, Y)]
    regressor.fit(X, Y, sample_weight=w)
    out['ComponentsRidgeWeighted'] = regressor.predict(X).ravel().tolist()
    out['ComponentsRidgeWeightedScore'] = [regressor.score(X, Y, sample_weight=w)]
    out['ComponentsRidgeAlpha10'] = module.MultiOutputRegressor(Ridge(alpha=10.0)).fit(X, Y).predict(X).ravel().tolist()
    X32, Y32 = X.astype(np.float32), Y.astype(np.float32)
    narrow = module.MultiOutputRegressor(Ridge(alpha=0.5), n_jobs=2).fit(X32, Y32, sample_weight=w)
    out['ComponentsRidge32Weighted'] = narrow.predict(X32).ravel().tolist()
    chain32 = module.RegressorChain(Ridge(alpha=0.5), order=[2, 0, 1]).fit(X32, Y32, sample_weight=w)
    out['ComponentsRegressorChain32Weighted'] = chain32.predict(X32).ravel().tolist()
    wide = module.RegressorChain(Ridge(alpha=0.5), order=[2, 0, 1], cv=3)
    out['ComponentsWidenedRegressorChainCV'] = wide.fit(X32, Y, sample_weight=w).predict(X32).ravel().tolist()
    wide.set_params(cv=None)
    out['ComponentsWidenedRegressorChain'] = wide.fit(X32, Y).predict(X32).ravel().tolist()
    wide_classifier = module.ClassifierChain(
        RidgeClassifier(), order=[1, 0, 2], chain_method='decision_function',
    ).fit(X32, binary)
    out['ComponentsWidenedClassifierChainDecision'] = wide_classifier.decision_function(X32).ravel().tolist()
    wide_classifier.set_params(cv=3).fit(X32, binary)
    out['ComponentsWidenedClassifierChainCVDecision'] = wide_classifier.decision_function(X32).ravel().tolist()
    out['ComponentsWidenedClassifierChainCVLabels'] = wide_classifier.predict(X32).ravel().tolist()
    import contextlib, io
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        chain = module.RegressorChain(Ridge(alpha=0.5), order=[2, 0, 1], verbose=True).fit(X, Y)
    out['ComponentsChainVerbose'] = verbose_lines(log.getvalue())
    out['ComponentsRegressorChain'] = chain.predict(X).ravel().tolist()
    out['ComponentsRegressorChainScore'] = [chain.score(X, Y)]
    decision = module.ClassifierChain(RidgeClassifier(), order=[1, 0, 2], chain_method='decision_function').fit(X, binary)
    out['ComponentsDecisionChainLabels'] = decision.predict(X).ravel().tolist()
    out['ComponentsDecisionChain'] = decision.decision_function(X).ravel().tolist()
    out['ComponentsDecisionChainScore'] = [decision.score(X, binary, sample_weight=w)]
    labels = module.ClassifierChain(RidgeClassifier(), order=[2, 0, 1]).fit(X, multiclass)
    out['ComponentsLabelChainLabels'] = labels.predict(X).ravel().tolist()
    independent = module.MultiOutputClassifier(RidgeClassifier()).fit(X, multiclass)
    out['ComponentsIndependentLabels'] = independent.predict(X).ravel().tolist()
    out['ComponentsIndependentScore'] = [independent.score(X, multiclass)]
    random = module.ClassifierChain(RidgeClassifier(), order='random', random_state=3).fit(X, multiclass)
    out['ComponentsRandomOrder'] = random.order_.tolist()
    out['ComponentsRandomLabels'] = random.predict(X).ravel().tolist()
    from sklearn.ensemble import RandomForestClassifier
    X32 = X.astype(np.float32)
    forest = module.MultiOutputClassifier(RandomForestClassifier(n_estimators=5, random_state=0))
    out['ComponentsForestProba2'] = forest.fit(X32, multiclass.astype(float)).predict_proba(X32)[2].ravel().tolist()
    forest_chain = module.ClassifierChain(RandomForestClassifier(n_estimators=5, random_state=0), chain_method='predict_proba')
    out['ComponentsForestChainProba'] = forest_chain.fit(X32, binary.astype(float)).predict_proba(X32).ravel().tolist()
    rare = binary.astype(float)
    rare[:, 0] = -5
    rare[0, 0] = 9
    uneven = binary.copy()
    uneven[:, 0] = (i < 4) | (i == 7)
    label_cv = module.ClassifierChain(RidgeClassifier(), order=[0, 2, 1], cv=3)
    out['ComponentsClassifierChainIntegerCVLabels'] = label_cv.fit(X, uneven).predict(X).ravel().tolist()
    weighted_cv = module.RegressorChain(Ridge(alpha=0.5), order=[2, 0, 1], cv=KFold(3))
    out['ComponentsRegressorChainCVWeighted'] = weighted_cv.fit(X, Y, sample_weight=w).predict(X).ravel().tolist()
    fixed_folds = list(KFold(3, shuffle=True, random_state=7).split(X))
    fixed_regression = module.RegressorChain(Ridge(alpha=0.5), order=[2, 0, 1], cv=fixed_folds[::-1])
    out['ComponentsRegressorChainFixedCV'] = fixed_regression.fit(X, Y).predict(X).ravel().tolist()
    fixed_classification = module.ClassifierChain(
        RidgeClassifier(), order=[0, 2, 1], chain_method='decision_function', cv=fixed_folds,
    )
    out['ComponentsDecisionChainFixedCV'] = fixed_classification.fit(X, uneven).decision_function(X).ravel().tolist()
    class PerLinkKFold:
        def __init__(self, threshold):
            self.threshold = threshold

        def get_n_splits(self, features, target, groups=None):
            return 2 if target[0] > self.threshold else 3

        def split(self, features, target, groups=None):
            folds = self.get_n_splits(features, target)
            return KFold(folds, shuffle=True, random_state=7 + features.shape[1]).split(features)

    custom_regression = module.RegressorChain(Ridge(alpha=0.5), order=[2, 0, 1], cv=PerLinkKFold(-6.0))
    out['ComponentsRegressorChainCustomCV'] = custom_regression.fit(X, Y).predict(X).ravel().tolist()
    custom_classification = module.ClassifierChain(
        LogisticRegression(tol=1e-10, max_iter=1000),
        chain_method=['predict_proba', 'decision_function', 'predict'], cv=PerLinkKFold(0.5),
    ).fit(X, uneven)
    assert custom_classification.chain_method_ == 'predict_proba'
    out['ComponentsLogisticChainCustomCVProba'] = custom_classification.predict_proba(X).ravel().tolist()
    out['ComponentsLogisticChainCustomCVLabels'] = custom_classification.predict(X).ravel().tolist()
    preferred = module.ClassifierChain(
        RidgeClassifier(), order=[0, 2, 1], cv=3,
        chain_method=['predict_proba', 'decision_function', 'predict'],
    ).fit(X, uneven)
    assert preferred.chain_method_ == 'decision_function'
    out['ComponentsDecisionChainPreferenceCV'] = preferred.decision_function(X).ravel().tolist()
    shuffled_cv = module.ClassifierChain(
        RidgeClassifier(), order=[0, 2, 1], chain_method='decision_function',
        cv=StratifiedKFold(3, shuffle=True, random_state=7),
    )
    out['ComponentsDecisionChainShuffledCV'] = shuffled_cv.fit(X, uneven).decision_function(X).ravel().tolist()
    for suffix, cv in [('KFold', KFold(3)), ('IntegerCV', 3)]:
        regression = module.RegressorChain(Ridge(alpha=0.5), order=[2, 0, 1], cv=cv)
        out['ComponentsRegressorChain' + suffix] = regression.fit(X, Y).predict(X).ravel().tolist()
        classification = module.ClassifierChain(
            RidgeClassifier(), order=[0, 2, 1], chain_method='decision_function', cv=cv,
        )
        out['ComponentsDecisionChain' + suffix] = classification.fit(X, uneven).decision_function(X).ravel().tolist()
        forest_cv = module.ClassifierChain(
            RandomForestClassifier(n_estimators=5, random_state=0), chain_method='predict_proba', cv=cv,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='The least populated class in y has only')
            warnings.filterwarnings('ignore', message='Number of classes in training fold')
            out['ComponentsForestChain' + suffix] = forest_cv.fit(X32, rare).predict_proba(X32).ravel().tolist()
    logistic = LogisticRegression(tol=1e-10, max_iter=1000)
    independent = module.MultiOutputClassifier(logistic).fit(X, multiclass)
    out['ComponentsLogisticIndependentLabels'] = independent.predict(X).ravel().tolist()
    out['ComponentsLogisticIndependentProba'] = independent.predict_proba(X)[2].ravel().tolist()
    for suffix, cv in [('', None), ('CV', 3)]:
        logistic_chain = module.ClassifierChain(
            logistic, order=[2, 0, 1], chain_method='predict_proba', cv=cv,
        ).fit(X, binary)
        out['ComponentsLogisticChain' + suffix + 'Labels'] = logistic_chain.predict(X).ravel().tolist()
        out['ComponentsLogisticChain' + suffix + 'Proba'] = logistic_chain.predict_proba(X).ravel().tolist()
    return out


def weighted_regressor_updates(module, np, *, named):
    from sklearn import config_context
    from sklearn.neural_network import MLPRegressor

    results = {}
    for dtype, bits in ((np.float32, 32), (np.float64, 64)):
        X = np.arange(8, dtype=dtype).reshape(4, 2) * 0.25
        rows = np.arange(4, dtype=dtype)
        Y = np.column_stack([rows, (3 - rows) * 0.5])
        if named:
            from pandas import DataFrame
            X = DataFrame(X, columns=['a', 'b'])
        model = module.MultiOutputRegressor(MLPRegressor(
            hidden_layer_sizes=(3,), activation='identity', solver='sgd',
            shuffle=False, learning_rate_init=0.025, random_state=42,
        ))
        with config_context(enable_metadata_routing=True):
            model.estimator.set_partial_fit_request(sample_weight=True)
            model.partial_fit(X, Y, sample_weight=np.arange(9, dtype=float)[7::-2])
            results[f'ComponentsMLPIncrementalFirst{bits}Weighted'] = model.predict(X).ravel().tolist()
            model.partial_fit(X, Y + 0.5)
            results[f'ComponentsMLPIncrementalSecond{bits}Weighted'] = model.predict(X).ravel().tolist()
            model.estimator.set_partial_fit_request(sample_weight='batch_weights')
            model.partial_fit(X, Y + 0.5, batch_weights=np.arange(1, 5, dtype=float))
            results[f'ComponentsMLPIncrementalAlias{bits}Weighted'] = model.predict(X).ravel().tolist()
    return results


def classifier_components(module, np, *, named=False):
    """Single-target probability, weight and List-label interoperability."""
    import warnings

    from sklearn.pipeline import make_pipeline

    from sklearn import config_context
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.dummy import DummyClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    i = np.arange(12)
    X = (i * i + 0.1 * i).reshape(-1, 1)
    X32 = X.astype(np.float32)
    multiclass = np.column_stack([np.where(i < 6, -3., 4.), np.where(i < 4, 8., np.where(i < 8, 11., 19.))])
    binary = multiclass.copy()
    binary[binary[:, 1] == 19., 1] = 11.
    tree = DecisionTreeClassifier(max_depth=2, random_state=17)
    wrapped_tree = module.MultiOutputClassifier(tree).fit(X32, multiclass)
    tree_chain = module.ClassifierChain(tree, chain_method='predict_proba', cv=3).fit(X32, binary)
    rare = binary.copy()
    rare[:, 0] = np.where(i == 11, 4., -3.)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The least populated class in y has only')
        warnings.filterwarnings('ignore', message='Number of classes in training fold')
        rare_chain = module.ClassifierChain(tree, chain_method='predict_proba', cv=3).fit(X32, rare)
    constant = np.zeros_like(X32)
    log_chain = module.ClassifierChain(tree, chain_method='predict_log_proba', cv=3).fit(constant, binary)
    knn = module.MultiOutputClassifier(KNeighborsClassifier(n_neighbors=3, algorithm='brute')).fit(X, multiclass)
    weights = (i % 3 + 1).astype(float)
    bayes = module.MultiOutputClassifier(GaussianNB()).fit(X, multiclass, sample_weight=weights)
    with config_context(enable_metadata_routing=True):
        bayes_chain = module.ClassifierChain(
            GaussianNB().set_fit_request(sample_weight=True), chain_method='predict_proba',
        ).fit(X, binary, sample_weight=weights)
    integer_targets = multiclass.astype(np.int64)
    list_bayes = module.MultiOutputClassifier(GaussianNB(), n_jobs=2).fit(X, integer_targets, sample_weight=weights)
    with config_context(enable_metadata_routing=True):
        requested = GaussianNB().set_fit_request(sample_weight='row_weights')
        routed = module.MultiOutputClassifier(requested, n_jobs=2).fit(
            X, integer_targets, row_weights=weights,
        )
        routed_chain = module.ClassifierChain(
            requested, chain_method='predict_proba', cv=3,
        ).fit(X, binary.astype(np.int64), row_weights=weights)
        nested_classifier = make_pipeline(
            'passthrough', module.MultiOutputClassifier(requested, n_jobs=2),
        ).fit(X, integer_targets, row_weights=weights)
        nested_chain = make_pipeline(
            'passthrough', module.ClassifierChain(requested, chain_method='predict_proba', cv=3),
        ).fit(X, binary.astype(np.int64), row_weights=weights)
    incremental = module.MultiOutputClassifier(GaussianNB(), n_jobs=2)
    # Mojo resolves the alias into sklearn's explicit per-output declarations.
    incremental.partial_fit(X[:6], integer_targets[:6], classes=list_bayes.classes_)
    incremental.partial_fit(X[6:], integer_targets[6:])
    weighted = module.MultiOutputClassifier(GaussianNB(), n_jobs=2)
    weighted_X = X
    if named:
        from pandas import DataFrame
        weighted_X = DataFrame(X, columns=['time'])
    weighted.partial_fit(
        weighted_X[:6], integer_targets[:6], classes=list_bayes.classes_, sample_weight=weights[:6],
    )
    if named:
        assert weighted.feature_names_in_.tolist() == ['time']
    weighted.partial_fit(weighted_X[6:], integer_targets[6:], sample_weight=[3, 0, 2, 2, 1, 1])
    weighted_probabilities = weighted.predict_proba(weighted_X)
    with config_context(enable_metadata_routing=True):
        routed_update = module.MultiOutputClassifier(
            GaussianNB().set_partial_fit_request(classes=True, sample_weight=True), n_jobs=2,
        )
        routed_update.partial_fit(
            weighted_X[:6], integer_targets[:6], classes=list_bayes.classes_, sample_weight=weights[:6],
        )
        if named:
            assert routed_update.feature_names_in_.tolist() == ['time']
        routed_update.estimator.set_partial_fit_request(sample_weight='batch_weights')
        routed_update.partial_fit(weighted_X[6:], integer_targets[6:], batch_weights=[3, 0, 2, -1, 2, 2])
    routed_update_probabilities = routed_update.predict_proba(weighted_X)
    list_chain = module.ClassifierChain(GaussianNB(), chain_method='predict_proba', cv=3).fit(
        X, binary.astype(np.int64)
    )
    lda = module.MultiOutputClassifier(LinearDiscriminantAnalysis()).fit(X, multiclass)
    dummy = module.MultiOutputClassifier(DummyClassifier()).fit(
        X, integer_targets, sample_weight=weights
    )
    dummy32 = module.MultiOutputClassifier(DummyClassifier()).fit(
        X32, multiclass.astype(np.float32), sample_weight=weights
    )
    dummy_chain = module.ClassifierChain(
        DummyClassifier(), order=[1, 0], chain_method='predict_proba', cv=3,
    ).fit(X, binary)
    svc = module.MultiOutputClassifier(SVC(kernel='linear')).fit(X, integer_targets)
    svc_chain = module.ClassifierChain(
        SVC(kernel='linear'), chain_method='decision_function', cv=3,
    ).fit(X, binary.astype(np.int64))
    return {
        'ComponentsDummyWeightedLabels': dummy.predict(X).ravel().tolist(),
        'ComponentsDummyWeightedProba': dummy.predict_proba(X)[1].ravel().tolist(),
        'ComponentsDummy32WeightedLabels': dummy32.predict(X32).ravel().tolist(),
        'ComponentsDummy32WeightedProba': dummy32.predict_proba(X32)[1].ravel().tolist(),
        'ComponentsDummyChainCVLabels': dummy_chain.predict(X).ravel().tolist(),
        'ComponentsDummyChainCVProba': dummy_chain.predict_proba(X).ravel().tolist(),
        'ComponentsDummyChainCVLogProba': dummy_chain.predict_log_proba(X).ravel().tolist(),
        'ComponentsSVCLabels': svc.predict(X).ravel().tolist(),
        'ComponentsSVCChainCVLabels': svc_chain.predict(X).ravel().tolist(),
        'ComponentsSVCChainCVDecision': svc_chain.decision_function(X).ravel().tolist(),
        'ComponentsGaussianNBListLabels': list_bayes.predict(X).ravel().tolist(),
        'ComponentsGaussianNBListProba': list_bayes.predict_proba(X)[1].ravel().tolist(),
        'ComponentsGaussianNBRoutedLabels': routed.predict(X).ravel().tolist(),
        'ComponentsGaussianNBRoutedProba': routed.predict_proba(X)[1].ravel().tolist(),
        'ComponentsGaussianNBChainRoutedCVProba': routed_chain.predict_proba(X).ravel().tolist(),
        'ComponentsGaussianNBParentProba': nested_classifier.predict_proba(X)[1].ravel().tolist(),
        'ComponentsGaussianNBChainParentProba': nested_chain.predict_proba(X).ravel().tolist(),
        'ComponentsGaussianNBListIncrementalLabels': incremental.predict(X).ravel().tolist(),
        'ComponentsGaussianNBListIncrementalProba': incremental.predict_proba(X)[1].ravel().tolist(),
        'ComponentsGaussianNBRoutedClassesFirstLabels': incremental.estimators_[0].classes_.tolist(),
        'ComponentsGaussianNBRoutedClassesSecondLabels': incremental.estimators_[1].classes_.tolist(),
        'ComponentsGaussianNBWeightedIncrementalLabels': weighted.predict(weighted_X).ravel().tolist(),
        'ComponentsGaussianNBWeightedIncrementalFirstProba': weighted_probabilities[0].ravel().tolist(),
        'ComponentsGaussianNBWeightedIncrementalSecondProba': weighted_probabilities[1].ravel().tolist(),
        'ComponentsGaussianNBRoutedIncrementalLabels': routed_update.predict(weighted_X).ravel().tolist(),
        'ComponentsGaussianNBRoutedIncrementalFirstProba': routed_update_probabilities[0].ravel().tolist(),
        'ComponentsGaussianNBRoutedIncrementalSecondProba': routed_update_probabilities[1].ravel().tolist(),
        'ComponentsGaussianNBListChainCVLabels': list_chain.predict(X).ravel().tolist(),
        'ComponentsGaussianNBListChainCVProba': list_chain.predict_proba(X).ravel().tolist(),
        'ComponentsLDAListLabels': lda.predict(X).ravel().tolist(),
        'ComponentsLDAListProba': lda.predict_proba(X)[1].ravel().tolist(),
        'ComponentsTreeLabels': wrapped_tree.predict(X32).ravel().tolist(),
        'ComponentsTreeProba': wrapped_tree.predict_proba(X32)[1].ravel().tolist(),
        'ComponentsTreeChainCVProba': tree_chain.predict_proba(X32).ravel().tolist(),
        'ComponentsTreeChainCVLabels': tree_chain.predict(X32).ravel().tolist(),
        'ComponentsTreeChainMissingClassProba': rare_chain.predict_proba(X32).ravel().tolist(),
        'ComponentsTreeChainLogResponseProba': log_chain.predict_proba(constant).ravel().tolist(),
        'ComponentsTreeChainLogProba': log_chain.predict_log_proba(constant).ravel().tolist(),
        'ComponentsKNNLabels': knn.predict(X).ravel().tolist(),
        'ComponentsKNNProba': knn.predict_proba(X)[1].ravel().tolist(),
        'ComponentsGaussianNBLabels': bayes.predict(X).ravel().tolist(),
        'ComponentsGaussianNBProba': bayes.predict_proba(X)[1].ravel().tolist(),
        'ComponentsGaussianNBChainProba': bayes_chain.predict_proba(X).ravel().tolist(),
    }

if __name__ == '__main__':
    if '--oracle' in sys.argv:
        oracle(
            named='--named' in sys.argv, persistence='--persistence' in sys.argv,
            string_labels='--string-labels' in sys.argv,
            chain_string_labels='--chain-string-labels' in sys.argv,
            nested_fit_metadata='--nested-fit-metadata' in sys.argv,
            fit_params='--fit-params' in sys.argv,
            partial_fit_params='--partial-fit-params' in sys.argv,
            probability_availability='--probability-availability' in sys.argv,
            boolean_targets='--boolean-targets' in sys.argv,
            strided_responses='--strided-responses' in sys.argv,
            strided_fit_weights='--strided-fit-weights' in sys.argv,
            int32_chain_cv='--int32-chain-cv' in sys.argv,
            chain_cv_warnings='--chain-cv-warnings' in sys.argv,
            shuffled_chain_cv='--shuffled-chain-cv' in sys.argv,
            configuration='--configuration' in sys.argv,
        )
    else:
        # The oracle runtime is validation-only and can be supplied explicitly.
        python = os.environ.get('MOXIE_REFERENCE_PYTHON', sys.executable)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        command = [python, __file__, '--oracle']
        if '--configuration' in sys.argv:
            expected = json.loads(subprocess.check_output(
                command + ['--configuration'], env=env, text=True,
            ))
            actual = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput/test_configuration')], env=env, text=True,
            ).splitlines()
            assert actual == expected, (actual, expected)
            print(f'PASS: {len(expected)} exact sklearn configuration comparisons')
            sys.exit(0)
        if '--chain-cv-warnings' in sys.argv:
            reference = json.loads(subprocess.check_output(
                command + ['--chain-cv-warnings'], env=env, text=True,
            ))
            output = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput/test_chain_cv_warnings')], env=env, text=True,
            )
            actual = output.splitlines()
            assert actual == reference, (actual, reference)
            print(f'PASS: {len(reference)} exact sklearn chain CV warnings')
            sys.exit(0)
        if '--strided-responses' in sys.argv:
            reference = json.loads(subprocess.check_output(
                command + ['--strided-responses'], env=env, text=True,
            ))
            output = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput/test_responses')], env=env, text=True,
            )
            actual = {}
            for line in output.splitlines():
                if line.startswith('PARITY '):
                    _, key, value = line.split()
                    actual.setdefault(key, []).append(float(value))
            assert actual == reference, (actual, reference)
            print(f'PASS: {len(reference)} exact sklearn comparisons for strided multioutput responses')
            sys.exit(0)
        for flag, binary, subject in [
            ('--fit-params', 'test_fit_params', 'fit parameters'),
            ('--partial-fit-params', 'test_partial_fit_params', 'partial_fit parameters'),
            ('--probability-availability', 'test_probability_availability', 'probability availability'),
            ('--boolean-targets', 'test_boolean_targets', 'Boolean targets'),
            ('--strided-fit-weights', 'test_strided_fit_weights', 'strided fit weights'),
            ('--int32-chain-cv', 'test_int32_chain_cv', 'Int32 chain CV'),
            ('--shuffled-chain-cv', 'test_shuffled_chain_cv', 'unseeded shuffled chain CV'),
        ]:
            if flag not in sys.argv:
                continue
            reference = json.loads(subprocess.check_output(
                command + [flag], env=env, text=True,
            ))
            output = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput' / binary)], env=env, text=True,
            )
            actual = {}
            for line in output.splitlines():
                key, value = line.split()
                actual.setdefault(key, []).append(float(value))
            if flag in ('--boolean-targets', '--probability-availability', '--strided-fit-weights'):
                assert actual.keys() == reference.keys(), (actual.keys(), reference.keys())
                for key, expected in reference.items():
                    tolerance = None
                    if flag == '--boolean-targets' and key.endswith('_proba'):
                        tolerance = (1e-12, 1e-14)
                    if flag == '--probability-availability' and key.endswith(('_decisions', '_log_probabilities')):
                        # StandardScaler moments, SVC responses and logarithms
                        # can differ in their floating-point operation order.
                        tolerance = (1e-10, 1e-12)
                    if flag == '--strided-fit-weights' and key != 'independent_labels':
                        # Float32 Ridge arithmetic and the chains' static augmentation dtype.
                        tolerance = (2e-5, 2e-6)
                    if tolerance is not None:
                        relative, absolute = tolerance
                        assert len(actual[key]) == len(expected), key
                        assert all(
                            math.isclose(a, b, rel_tol=relative, abs_tol=absolute)
                            for a, b in zip(actual[key], expected)
                        ), (key, actual[key], expected)
                    else:
                        assert actual[key] == expected, (key, actual[key], expected)
                print(f'PASS: {len(reference)} sklearn comparisons for multioutput {subject}')
            else:
                assert actual == reference, (actual, reference)
                print(f'PASS: {len(reference)} exact sklearn comparisons for multioutput {subject}')
            sys.exit(0)
        if '--nested-fit-metadata' in sys.argv:
            reference = json.loads(subprocess.check_output(
                command + ['--nested-fit-metadata'], env=env, text=True,
            ))
            output = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput/test_nested_fit_metadata')], env=env, text=True,
            )
            actual = {}
            for line in output.splitlines():
                key, value = line.split()
                actual.setdefault(key, []).append(float(value))
            assert actual.keys() == reference.keys(), (actual.keys(), reference.keys())
            for key, expected in reference.items():
                observed = actual[key]
                if key.endswith('_LABELS'):
                    matches = observed == expected
                else:
                    # Scaling, Ridge solves, and GaussianNB moments and
                    # normalization can differ in operation order.
                    # Float32 chains also keep their configured augmentation dtype.
                    tolerance = 2e-5 if key.startswith('F32_') else 1e-12
                    matches = len(observed) == len(expected) and all(
                        math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
                        for a, b in zip(observed, expected)
                    )
                assert matches, (key, observed, expected)
            print(f'PASS: {len(reference)} sklearn comparisons for nested multioutput fit weights')
            sys.exit(0)
        if '--chain-string-labels' in sys.argv:
            reference = json.loads(subprocess.check_output(
                command + ['--chain-string-labels'], env=env, text=True,
            ))
            output = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput/test_chain_string_labels')], env=env, text=True,
            )
            actual = {}
            for line in output.splitlines():
                key, value = line.split(' ', 1)
                actual.setdefault(key, []).append(value if key.endswith('_LABEL') else float(value))
            assert actual.keys() == reference.keys(), (actual.keys(), reference.keys())
            for key, expected in reference.items():
                observed = actual[key]
                if key.endswith('_PROBA'):
                    # GaussianNB moments and probability normalization use different reduction orders.
                    matches = len(observed) == len(expected) and all(
                        math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                        for a, b in zip(observed, expected)
                    )
                else:
                    matches = observed == expected
                assert matches, (key, observed, expected)
            print(f'PASS: {len(reference)} sklearn comparisons for UTF-8 chain predictions, weighted score and CV responses')
            sys.exit(0)
        if '--string-labels' in sys.argv:
            reference = json.loads(subprocess.check_output(
                command + ['--string-labels'], env=env, text=True,
            ))
            output = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput/test_string_labels')], env=env, text=True,
            )
            actual = {}
            for line in output.splitlines():
                key, value = line.split(' ', 1)
                actual.setdefault(key, []).append(float(value) if key in ('PROBA', 'SCORE') else value)
            assert actual == reference, (actual, reference)
            print('PASS: string labels, class order, probabilities, subset accuracy and incremental predictions match sklearn exactly')
            sys.exit(0)
        if '--persistence' in sys.argv:
            reference = json.loads(subprocess.check_output(
                command + ['--persistence'], env=env, text=True,
            ))
            output = subprocess.check_output(
                [str(ROOT / 'builds/tests/multioutput/test_serialization')], env=env, text=True,
            )
            actual = {}
            for line in output.splitlines():
                if line.startswith('PARITY '):
                    _, dtype, *values = line.split()
                    actual[dtype] = [float(value) for value in values]
                elif line.startswith('PARITY_TEXT '):
                    _, fixture, *values = line.split()
                    actual[fixture] = values
            assert actual == reference, (actual, reference)
            print(f'PASS: {len(reference)} comparisons for persisted multioutput predictions, '
                  'classifier classes and probabilities, '
                  'chain order, and scores match sklearn exactly')
            sys.exit(0)
        if '--named' in sys.argv:
            command.append('--named')
        reference = json.loads(subprocess.check_output(command, env=env, text=True))
        output = ''.join(subprocess.check_output([str(ROOT/'builds/tests/multioutput'/name)], env=env, text=True)
                         for name in ('test_estimators', 'test_components', 'test_classifier_components'))
        actual = {'ComponentsChainVerbose': verbose_lines(output)}
        for line in output.splitlines():
            if line.startswith('PARITY '):
                _, name, *values = line.split()
                actual[name] = [float(v) for v in values]
        assert actual.keys() == reference.keys(), (actual, reference)
        assert actual['ComponentsChainVerbose'] == reference['ComponentsChainVerbose'], (
            actual['ComponentsChainVerbose'], reference['ComponentsChainVerbose'])
        for name in reference:
            assert len(actual[name]) == len(reference[name]), name
            if name == 'ComponentsChainVerbose':
                continue
            # Scores perform floating-point reductions; discrete predictions,
            # one-neighbor probabilities and seeded permutations must be exact.
            if name.startswith('ComponentsMLPIncremental'):
                # Native MLP batches and sklearn's BLAS can round in different orders.
                tolerance = 2e-6 if name.endswith('32Weighted') else 1e-12
                matches = all(math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)
                              for a, b in zip(actual[name], reference[name]))
            elif name.startswith('Components') and name.endswith('32Weighted'):
                # Float32 Ridge solves: both sides round to float32 (eps 1.2e-7);
                # values reach ~15, so allow 2e-5 absolute and relative error.
                matches = all(math.isclose(a, b, rel_tol=2e-5, abs_tol=2e-5)
                              for a, b in zip(actual[name], reference[name]))
            elif name.startswith('ComponentsLogistic') and name.endswith('Proba'):
                # Use the linear-model family's Float64 probability bound for
                # independently converged L-BFGS fits, including every chain link.
                matches = all(math.isclose(a, b, rel_tol=0.0, abs_tol=2e-6)
                              for a, b in zip(actual[name], reference[name]))
            elif name.startswith('ComponentsGaussianNB') and name.endswith('Proba'):
                # Weighted moments and log normalization use different reduction orders.
                matches = all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                              for a, b in zip(actual[name], reference[name]))
            elif name == 'ComponentsLDAListProba':
                # SVD and probability normalization can differ in rounding.
                matches = all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
                              for a, b in zip(actual[name], reference[name]))
            elif name == 'ComponentsSVCChainCVDecision':
                # Match the standalone SVM solver tolerance.
                matches = all(math.isclose(a, b, rel_tol=3e-5, abs_tol=3e-6)
                              for a, b in zip(actual[name], reference[name]))
            elif name in ('ComponentsDummyChainCVLogProba', 'ComponentsTreeChainLogProba'):
                # The component probabilities match exactly. Allow Float64
                # rounding in the logarithm and native text serialization.
                matches = all(math.isclose(a, b, rel_tol=0.0, abs_tol=2e-15)
                              for a, b in zip(actual[name], reference[name]))
            elif name.startswith(('ComponentsTree', 'ComponentsKNN', 'ComponentsDummy')):
                matches = actual[name] == reference[name]
            elif name.startswith('Components') and not name.endswith(('Labels', 'Order')) and 'Forest' not in name:
                # Float64 Ridge solves differ from LAPACK in operation order.
                # Weighted chains also propagate those differences between links.
                # Labels, orders and seeded forest probabilities stay exact.
                matches = all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                              for a, b in zip(actual[name], reference[name]))
            elif name.endswith('Score'):
                matches = all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                              for a, b in zip(actual[name], reference[name]))
            else:
                matches = actual[name] == reference[name]
            assert matches, (name, actual[name], reference[name])
        (ROOT/'builds/multioutput-parity.json').write_text(json.dumps({'reference_revision': REVISION, 'expected': reference, 'actual': actual}, indent=2)+'\n')
        print(f'PASS: {len(reference)} sklearn comparisons for predictions, probabilities, scores, weights and seeded order')
