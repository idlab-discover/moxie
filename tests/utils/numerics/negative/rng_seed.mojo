# expect-error: seed
import numojo as nm


def main() raises:
    _ = nm.random.rand(nm.Shape(3), seed=42)
