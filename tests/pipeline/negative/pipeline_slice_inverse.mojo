from moxie.decomposition import PCA
from moxie.pipeline import make_pipeline
from moxie.preprocessing import PolynomialFeatures, StandardScaler
from numojo import Shape, zeros


def main() raises:
    var X = zeros[DType.float64](Shape(2, 1))
    var pipe = make_pipeline(PolynomialFeatures(), PCA(n_components=1), StandardScaler())
    # An empty slice, a noninvertible leaf, and a pair with a noninvertible prefix.
    _ = pipe.slice[stop=0]().inverse_transform(X)
    _ = pipe.slice[stop=-1]().inverse_transform(X)
    _ = pipe.flat_slice[stop=-1]().inverse_transform(X)
