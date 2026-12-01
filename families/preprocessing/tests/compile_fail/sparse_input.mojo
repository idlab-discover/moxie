# expect-error: validate_dense
from moxie.preprocessing._validation import validate_dense
struct SparseFixture:
    def __init__(out self):
        pass
def main() raises:
    var x = SparseFixture()
    validate_dense(x)
