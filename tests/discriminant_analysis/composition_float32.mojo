"""Float32 composition contracts in a separate compiler invocation."""
from composition import check_composition


def main() raises:
    check_composition[DType.float32]()
