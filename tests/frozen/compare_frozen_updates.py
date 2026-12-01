"""Compare incremental, pairwise and inspection behavior with pinned sklearn."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import sklearn
from sklearn.exceptions import NotFittedError
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import get_tags

from compare_reference import load, REVISION

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sklearn-root', type=Path, required=True)
    parser.add_argument('--native', type=Path)
    args = parser.parse_args()
    source = args.sklearn_root.resolve()
    revision = subprocess.check_output(
        ['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True
    ).strip()
    if revision != REVISION:
        raise RuntimeError(f'Expected {REVISION}, got {revision}')
    subprocess.run(['git', '-C', str(source), 'diff', '--exit-code', 'HEAD', '--',
                    'sklearn/frozen/_frozen.py', 'sklearn/base.py'], check=True)
    for module in ('svm/_base.py', 'svm/_classes.py', 'tree/_classes.py', 'utils/_tags.py'):
        pinned = subprocess.check_output(
            ['git', '-C', str(source), 'show', f'{REVISION}:sklearn/{module}']
        )
        assert (Path(sklearn.__file__).parent / module).read_bytes() == pinned, module
    base = load('sklearn._moxie_updates_base', source / 'sklearn/base.py')
    Frozen = load('sklearn._moxie_updates_frozen', source / 'sklearn/frozen/_frozen.py').FrozenEstimator

    class RegressorProbe(base.RegressorMixin, base.BaseEstimator):
        def __init__(self):
            self.state = 0

        def __sklearn_is_fitted__(self):
            return self.state != 0

        def fit(self, X, y):
            raise AssertionError('inner fit must not run')

        def partial_fit(self, X, y, *, sample_weight=1):
            if sample_weight < 0:
                raise ValueError('invalid update weight')
            if y < 0:
                raise ValueError('invalid target')
            self.state += X + y * sample_weight
            return self

        def predict(self, X):
            return self.state

    class ClassifierProbe(base.ClassifierMixin, base.BaseEstimator):
        def __init__(self):
            self.state = 0
            self.classes_ = 0

        def __sklearn_is_fitted__(self):
            return self.classes_ != 0

        def fit(self, X, y):
            raise AssertionError('inner fit must not run')

        def partial_fit(self, X, y, classes=None):
            if not self.classes_ and classes is None:
                raise ValueError('classes required on first call')
            if classes is not None:
                if self.classes_ and classes != self.classes_:
                    raise ValueError('classes changed')
                self.classes_ = classes
            self.state += X + y
            return self

        def predict(self, X):
            return self.state

    class ClusterProbe(base.ClusterMixin, base.BaseEstimator):
        def __init__(self):
            self.state = 0

        def __sklearn_is_fitted__(self):
            return self.state != 0

        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            tags.input_tags.one_d_array = True
            tags.input_tags.two_d_array = False
            return tags

        def fit(self, X, y=None):
            raise AssertionError('inner fit must not run')

        def partial_fit(self, X, y=None):
            if X < 0:
                raise ValueError('invalid input')
            self.state += X + (y if y is not None else 0)
            return self

        def transform(self, X):
            return self.state + X

    def rejected(call, message):
        try:
            call()
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError('expected delegated error')

    expected = {}
    regression = Frozen(RegressorProbe())
    shared = base.clone(regression)
    params = regression.get_params()
    regression.partial_fit(2, 3)
    expected['regression_first'] = shared.predict(0)
    regression.fit(999, 999)
    nested = Frozen(shared)
    nested.partial_fit(3, 4)
    expected['regression_nested'] = regression.predict(0)
    rejected(lambda: shared.partial_fit(1, -1), 'invalid target')
    restored = Frozen(params['estimator'])
    regression.set_params(estimator=RegressorProbe())
    regression.partial_fit(1, 1)
    expected['regression_replaced'] = regression.predict(0)
    expected['regression_old'] = restored.predict(0)
    regression.set_params(**params)

    weighted = Frozen(RegressorProbe())
    alias = base.clone(weighted)
    assert not weighted.__sklearn_is_fitted__()
    Frozen(alias).partial_fit(2, 3, sample_weight=4)
    weighted.partial_fit(1, 2, sample_weight=3)
    rejected(lambda: alias.partial_fit(1, 2, sample_weight=-1), 'invalid update weight')
    expected['weighted_regression_state'] = alias.predict(0)

    pairwise = Frozen(SVC(kernel='precomputed', probability=False))
    assert not pairwise.__sklearn_is_fitted__()
    expected['pairwise_before_fit'] = int(get_tags(pairwise).input_tags.pairwise)
    nested_pairwise = Frozen(base.clone(pairwise))
    expected['pairwise_nested'] = int(get_tags(nested_pairwise).input_tags.pairwise)
    expected['probability_disabled'] = int(hasattr(nested_pairwise, 'predict_proba'))
    pairwise.set_params(estimator=SVC(kernel='linear', probability=True))
    expected['pairwise_replaced'] = int(get_tags(pairwise).input_tags.pairwise)
    expected['probability_enabled'] = int(hasattr(pairwise, 'predict_proba'))

    tree = DecisionTreeClassifier(max_depth=1, random_state=0)
    with np.testing.assert_raises(NotFittedError):
        _ = Frozen(tree).feature_importances_
    rows = np.arange(6)
    tree.fit(np.column_stack((rows, rows % 2)), np.where(rows < 3, 10, 20))
    importances = Frozen(tree).feature_importances_
    np.testing.assert_array_equal(importances, [1.0, 0.0])
    expected['feature_importance_first'], expected['feature_importance_second'] = map(int, importances)

    classifier = Frozen(ClassifierProbe())
    rejected(lambda: classifier.partial_fit(1, 2), 'classes required')
    classifier.partial_fit(1, 2, classes=7)
    classifier_clone = base.clone(classifier)
    classifier.partial_fit(3, 4)
    rejected(lambda: classifier.partial_fit(1, 2, classes=8), 'classes changed')
    expected['classifier_state'] = classifier_clone.predict(0)
    expected['classifier_classes'] = classifier_clone.estimator.classes_

    cluster = Frozen(ClusterProbe())
    assert base.is_clusterer(cluster)  # identity does not require fitted state
    expected['unfitted_cluster_clone_identity'] = int(base.is_clusterer(base.clone(cluster)))
    nested_cluster = Frozen(cluster)
    tags = cluster.__sklearn_tags__()
    expected['tags_one_d_array'] = int(tags.input_tags.one_d_array)
    expected['tags_two_d_array'] = int(tags.input_tags.two_d_array)
    expected['tags_skip_test'] = int(tags._skip_test)
    expected['tags_child_skip_test'] = int(cluster.estimator.__sklearn_tags__()._skip_test)
    expected['tags_nested_skip_test'] = int(nested_cluster.__sklearn_tags__()._skip_test)
    tags.input_tags.one_d_array = False
    tags._skip_test = False
    assert cluster.__sklearn_tags__().input_tags.one_d_array
    assert cluster.__sklearn_tags__()._skip_test
    cluster.partial_fit(3)
    nested_cluster.partial_fit(4, 5)
    cluster.fit(999, None)
    rejected(lambda: cluster.partial_fit(-1), 'invalid input')
    expected['cluster_state'] = cluster.transform(0)
    expected['cluster_identity'] = int(base.is_clusterer(cluster))
    expected['nested_cluster_identity'] = int(base.is_clusterer(nested_cluster))
    expected['regressor_identity'] = int(base.is_clusterer(regression))
    for method in ('fit_predict', 'fit_transform'):
        assert not hasattr(cluster, method)

    command = [str(args.native.resolve())] if args.native else [
        str(ROOT / 'builds/tests/frozen/test_frozen_updates')]
    output = subprocess.check_output(command, cwd=ROOT, text=True)
    actual = {}
    for line in output.splitlines():
        key, value = line.split()
        assert key not in actual, key
        actual[key] = int(value)
    assert actual == expected, (actual, expected)
    print(f'Passed {len(expected)} incremental, identity, tag and inspection comparisons at sklearn {REVISION}')


if __name__ == '__main__':
    main()
