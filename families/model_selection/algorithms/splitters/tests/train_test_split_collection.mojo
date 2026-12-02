from moxie.utils._random import RandomState
from moxie.model_selection import SplitLabels, SplitSize, TrainTestPartition, train_test_split
from numojo import Item, NDArray, NDArrayStrides, Shape
from std.testing import assert_equal, assert_raises


def dataset[dtype: DType]() raises -> List[NDArray[dtype]]:
    var arrays = List[NDArray[dtype]]()
    for index in range(4):
        var columns = index + 1
        var data = NDArray[dtype](Shape(12) if index == 0 else Shape(12, columns))
        for row in range(12):
            if index == 0:
                data[Item(row)] = row.cast[dtype]()
            else:
                for column in range(columns):
                    data[Item(row, column)] = Int(100 * index + 10 * row + column).cast[dtype]()
        if index == 0:
            arrays.append(data.view_with_layout(Shape(12), NDArrayStrides(-1), 11))
        else:
            arrays.append(data^)
    return arrays^


def emit_part[dtype: DType](name: String, index: Int, part: NDArray[dtype]) raises:
    var columns = part.shape[1] if part.ndim == 2 else 1
    print(name, index, part.ndim, part.shape[0], columns, String(dtype))
    for row in range(part.shape[0]):
        if part.ndim == 1:
            print(part[Item(row)])
        else:
            for column in range(columns):
                print(part[Item(row, column)])


def emit[dtype: DType](name: String, parts: List[NDArray[dtype]]) raises:
    assert_equal(len(parts), 8)
    for index in range(len(parts)):
        ref part = parts[index]
        var columns = index // 2 + 1
        assert_equal(part.ndim, 1 if columns == 1 else 2)
        if part.ndim == 2:
            assert_equal(part.shape[1], columns)
        emit_part(name, index, part)


def check_errors() raises:
    comptime Dense = NDArray[DType.float32]
    var arrays = dataset[DType.float32]()
    var rng = RandomState(42)
    with assert_raises(contains="requires at least one array"):
        _ = train_test_split(List[Dense](), rng)
    with assert_raises(contains="requires at least one array"):
        _ = train_test_split(List[Dense]())
    var original = arrays.pop()
    arrays.append(Dense(Shape(12, 1, 1)))
    with assert_raises(contains="rank-one or rank-two"):
        _ = train_test_split(arrays, rng)
    _ = arrays.pop()
    arrays.append(Dense(Shape(11)))
    with assert_raises(contains="inconsistent sample counts"):
        _ = train_test_split(arrays, rng)
    _ = arrays.pop()
    arrays.append(original^)
    var short_groups: List[String] = ["a", "b"]
    with assert_raises(contains="one entry per sample"):
        _ = train_test_split(arrays, rng, stratify=SplitLabels(short_groups))
    var untouched_rng = RandomState(42)
    assert_equal(rng.next_uint32(), untouched_rng.next_uint32())
    var parts = train_test_split(arrays, shuffle=False)
    var original_value = parts[0][Item(0)]
    arrays[0][Item(0)] = -999
    assert_equal(parts[0][Item(0)], original_value)
    parts[0][Item(1)] = -999
    assert_equal(arrays[0][Item(1)], 10)


def emit_mixed(name: String, parts: Tuple[
    NDArray[DType.float32], NDArray[DType.float32],
    NDArray[DType.int64], NDArray[DType.int64],
    NDArray[DType.float64], NDArray[DType.float64],
]) raises:
    emit_part(name, 0, parts[0])
    emit_part(name, 1, parts[1])
    emit_part(name, 2, parts[2])
    emit_part(name, 3, parts[3])
    emit_part(name, 4, parts[4])
    emit_part(name, 5, parts[5])


def check_mixed() raises:
    var first = dataset[DType.float32]()
    var second = dataset[DType.int64]()
    var third = dataset[DType.float64]()
    var labels: List[String] = ["z", "h", "z", "q", "h", "q", "h", "z", "q", "h", "q", "z"]
    var check_rng = RandomState(13)
    var control = RandomState(13)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [12, 12, 11]"):
        _ = train_test_split(first[0], second[1], NDArray[DType.float64](Shape(11)), check_rng)
    with assert_raises(contains="rank-one or rank-two"):
        _ = train_test_split(first[0], second[1], NDArray[DType.float64](Shape(12, 2, 2)), check_rng)
    with assert_raises(contains="stratification requires shuffle"):
        _ = train_test_split(first[0], second[1], third[2], check_rng, shuffle=False, stratify=SplitLabels(labels))
    assert_equal(check_rng.next_uint32(), control.next_uint32())

    var parts = train_test_split(
        first[0], second[1], third[2], shuffle=False,
        train_size=SplitSize(7), test_size=SplitSize(3),
    )
    emit_mixed("mixed_ordered", parts)
    first[0][Item(0)] = -999
    assert_equal(parts[0][Item(0)], 11)
    first[0][Item(0)] = 11
    parts[4][Item(0, 0)] = -999
    assert_equal(third[2][Item(0, 0)], 200)

    emit_mixed("mixed_stratified", train_test_split(
        first[0], second[1], third[2], random_state=42, test_size=SplitSize(0.4),
        stratify=SplitLabels(labels),
    ))
    var rng = RandomState(13)
    emit_mixed("mixed_stream_first", train_test_split(first[0], second[1], third[2], rng))
    emit_mixed("mixed_stream_second", train_test_split(first[0], second[1], third[2], rng))


def emit_four(name: String, parts: Tuple[
    NDArray[DType.float32], NDArray[DType.float32],
    NDArray[DType.int64], NDArray[DType.int64],
    NDArray[DType.float64], NDArray[DType.float64],
    NDArray[DType.int32], NDArray[DType.int32],
]) raises:
    emit_part(name, 0, parts[0])
    emit_part(name, 1, parts[1])
    emit_part(name, 2, parts[2])
    emit_part(name, 3, parts[3])
    emit_part(name, 4, parts[4])
    emit_part(name, 5, parts[5])
    emit_part(name, 6, parts[6])
    emit_part(name, 7, parts[7])


def check_four() raises:
    var X = dataset[DType.float32]()
    var y = dataset[DType.int64]()
    var weights = dataset[DType.float64]()
    var metadata = dataset[DType.int32]()
    var reversed_columns = metadata[3].view_with_layout(
        Shape(12, 4), NDArrayStrides(4, -1), 3,
    )
    var labels: List[String] = ["z", "h", "z", "q", "h", "q", "h", "z", "q", "h", "q", "z"]
    var rng = RandomState(13)
    var control = RandomState(13)
    with assert_raises(contains="ValueError: Found input variables with inconsistent numbers of samples: [12, 12, 12, 11]"):
        _ = train_test_split(X[0], y[1], weights[2], NDArray[DType.int32](Shape(11)), rng)
    with assert_raises(contains="rank-one or rank-two"):
        _ = train_test_split(X[0], y[1], weights[2], NDArray[DType.int32](Shape(12, 2, 2)), rng)
    var short_labels: List[String] = ["a", "b"]
    with assert_raises(contains="one entry per sample"):
        _ = train_test_split(X[0], y[1], weights[2], reversed_columns, rng, stratify=SplitLabels(short_labels))
    assert_equal(rng.next_uint32(), control.next_uint32())

    var parts = train_test_split(
        X[0], y[1], weights[2], reversed_columns, shuffle=False,
        train_size=SplitSize(7), test_size=SplitSize(3),
    )
    emit_four("four_ordered", parts)
    reversed_columns[Item(0, 0)] = -1
    assert_equal(parts[6][Item(0, 0)], 303)
    reversed_columns[Item(0, 0)] = 303
    parts[7][Item(0, 0)] = -1
    assert_equal(reversed_columns[Item(7, 0)], 373)

    emit_four("four_stratified", train_test_split(
        X[0], y[1], weights[2], reversed_columns, random_state=42,
        test_size=SplitSize(0.4), stratify=SplitLabels(labels),
    ))
    var stream = RandomState(13)
    emit_four("four_stream_first", train_test_split(X[0], y[1], weights[2], reversed_columns, stream))
    emit_four("four_stream_second", train_test_split(X[0], y[1], weights[2], reversed_columns, stream))


def emit_partition_pair[dtype: DType](
    name: String, index: Int, partition: TrainTestPartition, array: NDArray[dtype],
) raises:
    var parts = partition.apply(array)
    emit_part(name, index, parts[0])
    emit_part(name, index + 1, parts[1])


def emit_partition(name: String, partition: TrainTestPartition) raises:
    var X = dataset[DType.float32]()
    var y = dataset[DType.int64]()
    var weights = dataset[DType.float64]()
    var metadata = dataset[DType.int32]()
    var reversed_columns = metadata[3].view_with_layout(
        Shape(12, 4), NDArrayStrides(4, -1), 3,
    )
    var categories = dataset[DType.uint16]()
    var offsets = dataset[DType.int16]()
    emit_partition_pair(name, 0, partition, X[0])
    emit_partition_pair(name, 2, partition, y[1])
    emit_partition_pair(name, 4, partition, weights[2])
    emit_partition_pair(name, 6, partition, reversed_columns)
    emit_partition_pair(name, 8, partition, categories[1])
    emit_partition_pair(name, 10, partition, offsets[0])
    var labels: List[String] = ["z", "h", "z", "q", "h", "q", "h", "z", "q", "h", "q", "z"]
    var label_parts = partition.apply(labels)
    print(name, 12, "list", len(label_parts[0]))
    for label in label_parts[0]:
        print(label)
    print(name, 13, "list", len(label_parts[1]))
    for label in label_parts[1]:
        print(label)


def check_partition() raises:
    var rng = RandomState(13)
    var control = RandomState(13)
    with assert_raises(contains="n_samples must be positive"):
        _ = train_test_split(n_samples=0, rng=rng)
    with assert_raises(contains="invalid train/test sizes"):
        _ = train_test_split(12, rng, test_size=SplitSize(8), train_size=SplitSize(8))
    with assert_raises(contains="invalid train/test sizes"):
        # Individually valid counts can overflow Int when added.
        _ = train_test_split(
            9223372036854775807, rng,
            test_size=SplitSize(11), train_size=SplitSize(9223372036854775800),
        )
    var short_labels: List[String] = ["a", "b"]
    with assert_raises(contains="one entry per sample"):
        _ = train_test_split(12, rng, stratify=SplitLabels(short_labels))
    assert_equal(rng.next_uint32(), control.next_uint32())

    var partition = train_test_split(
        n_samples=12, shuffle=False, train_size=SplitSize(7), test_size=SplitSize(3),
    )
    with assert_raises(contains="inconsistent sample counts"):
        _ = partition.apply(NDArray[DType.float32](Shape(13)))
    with assert_raises(contains="inconsistent sample counts"):
        _ = partition.apply(short_labels)
    with assert_raises(contains="rank-one or rank-two"):
        _ = partition.apply(NDArray[DType.float32](Shape(12, 2, 2)))
    var data = dataset[DType.float32]()
    var parts = partition.apply(data[0])
    parts[0][Item(0)] = -999
    assert_equal(data[0][Item(0)], 11)
    data[0][Item(7)] = -999
    assert_equal(parts[1][Item(0)], 4)
    var repeated = partition.apply(data[0])
    assert_equal(repeated[0][Item(0)], 11)
    assert_equal(repeated[1][Item(0)], -999)

    emit_partition("partition_ordered", partition)
    var labels: List[String] = ["z", "h", "z", "q", "h", "q", "h", "z", "q", "h", "q", "z"]
    var label_parts = partition.apply(labels)
    labels[0] = "changed"
    assert_equal(label_parts[0][0], "z")
    label_parts[1][0] = "changed"
    assert_equal(labels[7], "z")
    labels[0] = "z"
    emit_partition("partition_stratified", train_test_split(
        12, random_state=42, test_size=SplitSize(0.4), stratify=SplitLabels(labels),
    ))
    var stream = RandomState(13)
    emit_partition("partition_stream_first", train_test_split(12, stream))
    emit_partition("partition_stream_second", train_test_split(12, stream))


def main() raises:
    check_errors()
    var single = dataset[DType.float32]()
    var wide = dataset[DType.float64]()
    var indices = dataset[DType.int64]()
    var groups: List[String] = ["z", "h", "z", "q", "h", "q", "h", "z", "q", "h", "q", "z"]
    var rng = RandomState(13)
    emit("ordered", train_test_split(single, shuffle=False, train_size=SplitSize(7), test_size=SplitSize(3)))
    emit("seeded", train_test_split(wide, random_state=42))
    emit("stratified", train_test_split(wide, random_state=42, test_size=SplitSize(0.4), stratify=SplitLabels(groups)))
    emit("stream_first", train_test_split(indices, rng))
    emit("stream_second", train_test_split(indices, rng))
    check_mixed()
    check_four()
    check_partition()
