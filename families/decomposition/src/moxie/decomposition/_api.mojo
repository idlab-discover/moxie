# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Public scikit-learn API declarations; all new operations are deferred."""
from moxie.decomposition._api_types import APIValue

struct MiniBatchSparsePCA(Movable):

    "API scaffold for sklearn.decomposition._sparse_pca.MiniBatchSparsePCA. Operations are deferred."

    var n_components: APIValue

    var alpha: APIValue

    var ridge_alpha: APIValue

    var max_iter: APIValue

    var callback: APIValue

    var batch_size: APIValue

    var verbose: APIValue

    var shuffle: APIValue

    var n_jobs: APIValue

    var method: APIValue

    var random_state: APIValue

    var tol: APIValue

    var max_no_improvement: APIValue

    var components_: APIValue

    var n_components_: APIValue

    var n_iter_: APIValue

    var mean_: APIValue

    var n_features_in_: APIValue

    var feature_names_in_: APIValue

    def get_metadata_routing(mut self) raises -> APIValue:
        "Scikit-learn signature: get_metadata_routing(self)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.get_metadata_routing is an API scaffold")

    def get_params(mut self, deep: Some[Movable] = True) raises -> APIValue:
        "Scikit-learn signature: get_params(self, deep=True)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.get_params is an API scaffold")

    def set_params(mut self, params: Some[Movable] = None) raises:
        "Scikit-learn signature: set_params(self, **params)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.set_params is an API scaffold")

    def set_output(mut self, *, transform: Some[Movable] = None) raises:
        "Scikit-learn signature: set_output(self, *, transform=None)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.set_output is an API scaffold")

    def fit_transform(mut self, X: Some[Movable], y: Some[Movable] = None, fit_params: Some[Movable] = None) raises -> APIValue:
        "Scikit-learn signature: fit_transform(self, X, y=None, **fit_params)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.fit_transform is an API scaffold")

    def get_feature_names_out(mut self, input_features: Some[Movable] = None) raises -> APIValue:
        "Scikit-learn signature: get_feature_names_out(self, input_features=None)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.get_feature_names_out is an API scaffold")

    def __init__(out self, n_components: Some[Movable] = None, *, alpha: Some[Movable] = 1, ridge_alpha: Some[Movable] = 0.01, max_iter: Some[Movable] = 1000, callback: Some[Movable] = None, batch_size: Some[Movable] = 3, verbose: Some[Movable] = False, shuffle: Some[Movable] = True, n_jobs: Some[Movable] = None, method: Some[Movable] = "lars", random_state: Some[Movable] = None, tol: Some[Movable] = 0.001, max_no_improvement: Some[Movable] = 10) raises:
        "Scikit-learn signature: __init__(self, n_components=None, *, alpha=1, ridge_alpha=0.01, max_iter=1000, callback=None, batch_size=3, verbose=False, shuffle=True, n_jobs=None, method='lars', random_state=None, tol=0.001, max_no_improvement=10)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.__init__ is an API scaffold")

    def fit(mut self, X: Some[Movable], y: Some[Movable] = None) raises:
        "Scikit-learn signature: fit(self, X, y=None)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.fit is an API scaffold")

    def transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: transform(self, X)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.transform is an API scaffold")

    def inverse_transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: inverse_transform(self, X)."
        raise Error("NotImplementedError: MiniBatchSparsePCA.inverse_transform is an API scaffold")

struct SparsePCA(Movable):

    "API scaffold for sklearn.decomposition._sparse_pca.SparsePCA. Operations are deferred."

    var n_components: APIValue

    var alpha: APIValue

    var ridge_alpha: APIValue

    var max_iter: APIValue

    var tol: APIValue

    var method: APIValue

    var n_jobs: APIValue

    var U_init: APIValue

    var V_init: APIValue

    var verbose: APIValue

    var random_state: APIValue

    var components_: APIValue

    var error_: APIValue

    var n_components_: APIValue

    var n_iter_: APIValue

    var mean_: APIValue

    var n_features_in_: APIValue

    var feature_names_in_: APIValue

    def get_metadata_routing(mut self) raises -> APIValue:
        "Scikit-learn signature: get_metadata_routing(self)."
        raise Error("NotImplementedError: SparsePCA.get_metadata_routing is an API scaffold")

    def get_params(mut self, deep: Some[Movable] = True) raises -> APIValue:
        "Scikit-learn signature: get_params(self, deep=True)."
        raise Error("NotImplementedError: SparsePCA.get_params is an API scaffold")

    def set_params(mut self, params: Some[Movable] = None) raises:
        "Scikit-learn signature: set_params(self, **params)."
        raise Error("NotImplementedError: SparsePCA.set_params is an API scaffold")

    def set_output(mut self, *, transform: Some[Movable] = None) raises:
        "Scikit-learn signature: set_output(self, *, transform=None)."
        raise Error("NotImplementedError: SparsePCA.set_output is an API scaffold")

    def fit_transform(mut self, X: Some[Movable], y: Some[Movable] = None, fit_params: Some[Movable] = None) raises -> APIValue:
        "Scikit-learn signature: fit_transform(self, X, y=None, **fit_params)."
        raise Error("NotImplementedError: SparsePCA.fit_transform is an API scaffold")

    def get_feature_names_out(mut self, input_features: Some[Movable] = None) raises -> APIValue:
        "Scikit-learn signature: get_feature_names_out(self, input_features=None)."
        raise Error("NotImplementedError: SparsePCA.get_feature_names_out is an API scaffold")

    def __init__(out self, n_components: Some[Movable] = None, *, alpha: Some[Movable] = 1, ridge_alpha: Some[Movable] = 0.01, max_iter: Some[Movable] = 1000, tol: Some[Movable] = 1e-08, method: Some[Movable] = "lars", n_jobs: Some[Movable] = None, U_init: Some[Movable] = None, V_init: Some[Movable] = None, verbose: Some[Movable] = False, random_state: Some[Movable] = None) raises:
        "Scikit-learn signature: __init__(self, n_components=None, *, alpha=1, ridge_alpha=0.01, max_iter=1000, tol=1e-08, method='lars', n_jobs=None, U_init=None, V_init=None, verbose=False, random_state=None)."
        raise Error("NotImplementedError: SparsePCA.__init__ is an API scaffold")

    def fit(mut self, X: Some[Movable], y: Some[Movable] = None) raises:
        "Scikit-learn signature: fit(self, X, y=None)."
        raise Error("NotImplementedError: SparsePCA.fit is an API scaffold")

    def transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: transform(self, X)."
        raise Error("NotImplementedError: SparsePCA.transform is an API scaffold")

    def inverse_transform(mut self, X: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: inverse_transform(self, X)."
        raise Error("NotImplementedError: SparsePCA.inverse_transform is an API scaffold")
