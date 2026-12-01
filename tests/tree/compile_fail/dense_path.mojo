from numojo import Shape, zeros
from moxie.tree import DecisionTreeClassifier

def main() raises:
    var estimator = DecisionTreeClassifier()
    var X = zeros[DType.float32](Shape(1, 1))
    _ = estimator.decision_path(X)
