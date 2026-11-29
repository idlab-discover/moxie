from moxie.linear_model import LogisticRegression
from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def main() raises:
    var pipe = make_pipeline(StandardScaler(), StandardScaler(), LogisticRegression())
    _ = pipe.slice[stop=0]().classes_()
    _ = pipe.slice[stop=-1]().get_classes()
    _ = pipe.flat_slice[stop=-1]().classes_()
    _ = pipe.flat_slice[1, 1]().get_classes()
