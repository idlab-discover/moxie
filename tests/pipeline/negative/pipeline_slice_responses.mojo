from moxie.linear_model import LogisticRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler
from numojo import Shape, zeros


def main() raises:
    var X = zeros[DType.float64](Shape(2, 1))
    var pipe = make_pipeline(StandardScaler(), StandardScaler(), LogisticRegression())
    _ = pipe.slice[stop=0]().decision_function(X)
    _ = pipe.flat_slice[stop=-1]().predict_log_proba(X)
    _ = pipe.flat_slice[]().score_samples(X)
