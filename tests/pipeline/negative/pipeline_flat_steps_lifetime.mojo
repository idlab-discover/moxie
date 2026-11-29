from moxie.pipeline import make_pipeline
from moxie.preprocessing import StandardScaler


def main() raises:
    var pipe = make_pipeline(StandardScaler(), StandardScaler(), StandardScaler())
    var steps = pipe.flat_steps()
    var moved = pipe^
    print(steps.names()[0], len(moved))
