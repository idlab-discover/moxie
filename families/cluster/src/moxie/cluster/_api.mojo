# Adapted from scikit-learn; authors: scikit-learn developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Public scikit-learn API declarations; all new operations are deferred."""
from moxie.cluster._api_types import APIValue
from std.memory import bitcast
from moxie.cluster._api_types import APIExpressionDefault

struct SpectralBiclustering(Movable):

    "API scaffold for sklearn.cluster._bicluster.SpectralBiclustering. Operations are deferred."

    var n_clusters: APIValue

    var method: APIValue

    var n_components: APIValue

    var n_best: APIValue

    var svd_method: APIValue

    var n_svd_vecs: APIValue

    var mini_batch: APIValue

    var init: APIValue

    var n_init: APIValue

    var random_state: APIValue

    var rows_: APIValue

    var columns_: APIValue

    var row_labels_: APIValue

    var column_labels_: APIValue

    var biclusters_: APIValue

    var n_features_in_: APIValue

    var feature_names_in_: APIValue

    def get_metadata_routing(mut self) raises -> APIValue:
        "Scikit-learn signature: get_metadata_routing(self)."
        raise Error("NotImplementedError: SpectralBiclustering.get_metadata_routing is an API scaffold")

    def get_params(mut self, deep: Some[Movable] = True) raises -> APIValue:
        "Scikit-learn signature: get_params(self, deep=True)."
        raise Error("NotImplementedError: SpectralBiclustering.get_params is an API scaffold")

    def set_params(mut self, params: Some[Movable] = None) raises:
        "Scikit-learn signature: set_params(self, **params)."
        raise Error("NotImplementedError: SpectralBiclustering.set_params is an API scaffold")

    def get_indices(mut self, i: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: get_indices(self, i)."
        raise Error("NotImplementedError: SpectralBiclustering.get_indices is an API scaffold")

    def get_shape(mut self, i: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: get_shape(self, i)."
        raise Error("NotImplementedError: SpectralBiclustering.get_shape is an API scaffold")

    def get_submatrix(mut self, i: Some[Movable], data: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: get_submatrix(self, i, data)."
        raise Error("NotImplementedError: SpectralBiclustering.get_submatrix is an API scaffold")

    def __init__(out self, n_clusters: Some[Movable] = 3, *, method: Some[Movable] = "bistochastic", n_components: Some[Movable] = 6, n_best: Some[Movable] = 3, svd_method: Some[Movable] = "randomized", n_svd_vecs: Some[Movable] = None, mini_batch: Some[Movable] = False, init: Some[Movable] = "k-means++", n_init: Some[Movable] = 10, random_state: Some[Movable] = None) raises:
        "Scikit-learn signature: __init__(self, n_clusters=3, *, method='bistochastic', n_components=6, n_best=3, svd_method='randomized', n_svd_vecs=None, mini_batch=False, init='k-means++', n_init=10, random_state=None)."
        raise Error("NotImplementedError: SpectralBiclustering.__init__ is an API scaffold")

    def fit(mut self, X: Some[Movable], y: Some[Movable] = None) raises:
        "Scikit-learn signature: fit(self, X, y=None)."
        raise Error("NotImplementedError: SpectralBiclustering.fit is an API scaffold")

struct SpectralCoclustering(Movable):

    "API scaffold for sklearn.cluster._bicluster.SpectralCoclustering. Operations are deferred."

    var n_clusters: APIValue

    var svd_method: APIValue

    var n_svd_vecs: APIValue

    var mini_batch: APIValue

    var init: APIValue

    var n_init: APIValue

    var random_state: APIValue

    var rows_: APIValue

    var columns_: APIValue

    var row_labels_: APIValue

    var column_labels_: APIValue

    var biclusters_: APIValue

    var n_features_in_: APIValue

    var feature_names_in_: APIValue

    def get_metadata_routing(mut self) raises -> APIValue:
        "Scikit-learn signature: get_metadata_routing(self)."
        raise Error("NotImplementedError: SpectralCoclustering.get_metadata_routing is an API scaffold")

    def get_params(mut self, deep: Some[Movable] = True) raises -> APIValue:
        "Scikit-learn signature: get_params(self, deep=True)."
        raise Error("NotImplementedError: SpectralCoclustering.get_params is an API scaffold")

    def set_params(mut self, params: Some[Movable] = None) raises:
        "Scikit-learn signature: set_params(self, **params)."
        raise Error("NotImplementedError: SpectralCoclustering.set_params is an API scaffold")

    def get_indices(mut self, i: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: get_indices(self, i)."
        raise Error("NotImplementedError: SpectralCoclustering.get_indices is an API scaffold")

    def get_shape(mut self, i: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: get_shape(self, i)."
        raise Error("NotImplementedError: SpectralCoclustering.get_shape is an API scaffold")

    def get_submatrix(mut self, i: Some[Movable], data: Some[Movable]) raises -> APIValue:
        "Scikit-learn signature: get_submatrix(self, i, data)."
        raise Error("NotImplementedError: SpectralCoclustering.get_submatrix is an API scaffold")

    def __init__(out self, n_clusters: Some[Movable] = 3, *, svd_method: Some[Movable] = "randomized", n_svd_vecs: Some[Movable] = None, mini_batch: Some[Movable] = False, init: Some[Movable] = "k-means++", n_init: Some[Movable] = 10, random_state: Some[Movable] = None) raises:
        "Scikit-learn signature: __init__(self, n_clusters=3, *, svd_method='randomized', n_svd_vecs=None, mini_batch=False, init='k-means++', n_init=10, random_state=None)."
        raise Error("NotImplementedError: SpectralCoclustering.__init__ is an API scaffold")

    def fit(mut self, X: Some[Movable], y: Some[Movable] = None) raises:
        "Scikit-learn signature: fit(self, X, y=None)."
        raise Error("NotImplementedError: SpectralCoclustering.fit is an API scaffold")
