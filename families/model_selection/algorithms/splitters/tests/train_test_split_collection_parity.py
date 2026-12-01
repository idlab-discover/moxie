"""Compare collection and mixed-dtype overloads to pinned sklearn."""
import subprocess
import sys

import numpy as np

from parity import load_reference


def dataset(dtype):
    rows = np.arange(12, dtype=dtype)
    return [rows[::-1], *(
        100 * index + 10 * rows[:, None] + np.arange(index + 1, dtype=dtype)
        for index in range(1, 4)
    )]


def main():
    namespace, source, _ = load_reference()
    split = namespace["train_test_split"]
    assert split.__code__.co_filename == str(source)
    stream = np.random.RandomState(13)
    groups = ["z", "h", "z", "q", "h", "q", "h", "z", "q", "h", "q", "z"]
    mixed = (dataset(np.float32)[0], dataset(np.int64)[1], dataset(np.float64)[2])
    mixed_stream = np.random.RandomState(13)
    four = (*mixed, dataset(np.int32)[3][:, ::-1])
    four_stream = np.random.RandomState(13)
    partition_inputs = (*four, dataset(np.uint16)[1], dataset(np.int16)[0], groups)
    partition_stream = np.random.RandomState(13)
    cases = (
        ("ordered", dataset(np.float32), dict(shuffle=False, train_size=7, test_size=3)),
        ("seeded", dataset(np.float64), dict(random_state=42)),
        ("stratified", dataset(np.float64), dict(random_state=42, test_size=0.4, stratify=groups)),
        ("stream_first", dataset(np.int64), dict(random_state=stream)),
        ("stream_second", dataset(np.int64), dict(random_state=stream)),
        ("mixed_ordered", mixed, dict(shuffle=False, train_size=7, test_size=3)),
        ("mixed_stratified", mixed, dict(random_state=42, test_size=0.4, stratify=groups)),
        ("mixed_stream_first", mixed, dict(random_state=mixed_stream)),
        ("mixed_stream_second", mixed, dict(random_state=mixed_stream)),
        ("four_ordered", four, dict(shuffle=False, train_size=7, test_size=3)),
        ("four_stratified", four, dict(random_state=42, test_size=0.4, stratify=groups)),
        ("four_stream_first", four, dict(random_state=four_stream)),
        ("four_stream_second", four, dict(random_state=four_stream)),
        ("partition_ordered", partition_inputs, dict(shuffle=False, train_size=7, test_size=3)),
        ("partition_stratified", partition_inputs, dict(random_state=42, test_size=0.4, stratify=groups)),
        ("partition_stream_first", partition_inputs, dict(random_state=partition_stream)),
        ("partition_stream_second", partition_inputs, dict(random_state=partition_stream)),
    )
    lines = iter(subprocess.check_output([sys.argv[1]], text=True).splitlines())
    for name, arrays, options in cases:
        for index, part in enumerate(split(*arrays, **options)):
            header = next(lines).split()
            if isinstance(part, list):
                assert header == [name, str(index), "list", str(len(part))], header
                assert [next(lines) for _ in part] == part, (name, index)
                continue
            columns = 1 if part.ndim == 1 else part.shape[1]
            assert header == [
                name, str(index), str(part.ndim), str(len(part)), str(columns), part.dtype.name,
            ], header
            data = [part.dtype.type(next(lines)) for _ in range(part.size)]
            np.testing.assert_array_equal(data, part.reshape(-1), err_msg=f"{name}, output {index}")
    assert next(lines, None) is None
    print(f"PASS pinned sklearn train_test_split: {len(cases)} cases, "
          f"{sum(2 * len(arrays) for _, arrays, _ in cases)} exact outputs")


if __name__ == "__main__":
    main()
