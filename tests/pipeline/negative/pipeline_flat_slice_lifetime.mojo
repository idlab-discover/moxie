from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def main() raises:
    var pipe = make_pipeline(StandardScaler(), StandardScaler(), StandardScaler())
    var prefix = pipe.flat_slice[stop=-1]()
    var moved = pipe^
    print(prefix.step[-1]().__sklearn_is_fitted__(), len(moved))
