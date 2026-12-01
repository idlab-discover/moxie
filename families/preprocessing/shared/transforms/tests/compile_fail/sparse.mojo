# expect-error: normalize
from moxie.preprocessing._dense_transforms import normalize

def main() raises:
    var unsupported = [1.0,2.0]
    _ = normalize(unsupported)
