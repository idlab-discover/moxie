from moxie.isotonic import isotonic_regression


def main() raises:
    var y: List[Int32] = [1, 0]
    _ = isotonic_regression(y)
