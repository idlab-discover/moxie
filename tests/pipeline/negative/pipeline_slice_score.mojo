from moxie.cluster import DBSCAN
from moxie.neighbors import KernelDensity
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import Shape, zeros


def main() raises:
    var X = zeros[DType.float64](Shape(2, 1))
    var outliers = make_pipeline(StandardScaler(), StandardScaler(), DBSCAN())
    var density = make_pipeline(StandardScaler(), KernelDensity())
    _ = outliers.flat_slice[]().score(X)
    _ = density.slice[stop=0]().score(X)
    _ = density.slice[]().score(X, sample_weight=None)
