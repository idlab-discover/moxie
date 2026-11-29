# Bicluster metric semantics from scikit-learn. BSD-3-Clause, see LICENSES/scikit-learn.txt.
"""Agreement of two sets of dense biclusters."""

from std.math import abs, inf, isfinite, isnan

from numojo import Item, NDArray, Shape, zeros


def _check_membership[dtype: DType](membership: NDArray[dtype]) raises:
    comptime assert (
        dtype == DType.bool or dtype.is_integral() or dtype.is_floating_point()
    ), "expected a Boolean or real numeric membership array"
    if membership.ndim != 2 or membership.shape[0] == 0 or membership.shape[1] == 0:
        raise Error("ValueError: memberships must be nonempty rank-two matrices")
    comptime if dtype.is_floating_point():
        for row in range(membership.shape[0]):
            for column in range(membership.shape[1]):
                if not isfinite(Float64(membership[Item(row, column)])):
                    raise Error("ValueError: memberships must contain only finite values")


def _axis_overlap[a_dtype: DType, b_dtype: DType](
    a: NDArray[a_dtype], b: NDArray[b_dtype], i: Int, j: Int,
) raises -> Tuple[Float64, Float64, Float64]:
    var a_size: Float64 = 0.0
    var b_size: Float64 = 0.0
    var intersection: Float64 = 0.0
    for column in range(a.shape[1]):
        var a_member = Float64(a[Item(i, column)])
        var b_member = Float64(b[Item(j, column)])
        a_size += a_member
        b_size += b_member
        intersection += a_member * b_member
    return (a_size, b_size, intersection)


def _jaccard[
    a_row_dtype: DType, a_col_dtype: DType, b_row_dtype: DType, b_col_dtype: DType,
](
    a_rows: NDArray[a_row_dtype], a_columns: NDArray[a_col_dtype],
    b_rows: NDArray[b_row_dtype], b_columns: NDArray[b_col_dtype], i: Int, j: Int,
) raises -> Float64:
    var a_rows_size, b_rows_size, shared_rows = _axis_overlap(a_rows, b_rows, i, j)
    var a_columns_size, b_columns_size, shared_columns = _axis_overlap(
        a_columns, b_columns, i, j,
    )
    var intersection = shared_rows * shared_columns
    var union = a_rows_size * a_columns_size + b_rows_size * b_columns_size - intersection
    return intersection / union


def _assignment_score(
    similarities: NDArray[DType.float64], cost_scale: Float64,
) raises -> Float64:
    var small_count = similarities.shape[0]
    var large_count = similarities.shape[1]

    # Rectangular Hungarian assignment. Index zero is the unmatched root.
    var row_potential = List[Float64](length=small_count + 1, fill=0.0)
    var column_potential = List[Float64](length=large_count + 1, fill=0.0)
    var matched_row = List[Int](length=large_count + 1, fill=0)
    var predecessor = List[Int](length=large_count + 1, fill=0)
    var slack = List[Float64](length=large_count + 1, fill=0.0)
    var reached = List[Bool](length=large_count + 1, fill=False)
    var infinity = inf[DType.float64]()
    for row in range(1, small_count + 1):
        for column in range(large_count + 1):
            slack[column] = infinity
            reached[column] = False
        matched_row[0] = row
        var column = 0
        while True:
            reached[column] = True
            var current_row = matched_row[column]
            var next_column = 0
            var delta = infinity
            for candidate in range(1, large_count + 1):
                if reached[candidate]:
                    continue
                var offset = (current_row - 1) * large_count + candidate - 1
                var reduced = (
                    (1.0 - similarities.unsafe_get(offset)) * cost_scale
                    - row_potential[current_row] - column_potential[candidate]
                )
                if reduced < slack[candidate]:
                    slack[candidate] = reduced
                    predecessor[candidate] = column
                if slack[candidate] < delta:
                    delta = slack[candidate]
                    next_column = candidate
            # Adjust potentials to add the closest unreached column to the tree.
            if not isfinite(delta):
                raise Error("ValueError: bicluster assignment is infeasible")
            for candidate in range(large_count + 1):
                if reached[candidate]:
                    row_potential[matched_row[candidate]] += delta
                    column_potential[candidate] -= delta
                elif slack[candidate] != infinity:
                    slack[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break

        # Reverse the path to match the new row while keeping prior rows matched.
        while column != 0:
            var previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous

    var total: Float64 = 0.0
    for column in range(1, large_count + 1):
        var row = matched_row[column]
        if row != 0:
            var offset = (row - 1) * large_count + column - 1
            total += similarities.unsafe_get(offset)
    return total / Float64(large_count)


def consensus_score[
    a_row_dtype: DType, a_col_dtype: DType, b_row_dtype: DType, b_col_dtype: DType,
](
    a: Tuple[NDArray[a_row_dtype], NDArray[a_col_dtype]],
    b: Tuple[NDArray[b_row_dtype], NDArray[b_col_dtype]],
    *, similarity: String = "jaccard",
) raises -> Float64:
    """Match two sets of biclusters by their Cartesian-product Jaccard score."""
    if similarity != "jaccard":
        raise Error("ValueError: unknown bicluster similarity: " + similarity)
    return _consensus_score(
        a, b, _jaccard[a_row_dtype, a_col_dtype, b_row_dtype, b_col_dtype],
        same_grid=True,
    )


def consensus_score[
    a_row_dtype: DType, a_col_dtype: DType, b_row_dtype: DType, b_col_dtype: DType,
    Similarity: def(
        NDArray[a_row_dtype], NDArray[a_col_dtype],
        NDArray[b_row_dtype], NDArray[b_col_dtype], Int, Int,
    ) raises -> Float64,
](
    a: Tuple[NDArray[a_row_dtype], NDArray[a_col_dtype]],
    b: Tuple[NDArray[b_row_dtype], NDArray[b_col_dtype]],
    *, similarity: Similarity,
) raises -> Float64:
    """Evaluate a native callback on borrowed memberships and bicluster indices."""
    return _consensus_score(a, b, similarity)


def _consensus_score[
    a_row_dtype: DType, a_col_dtype: DType, b_row_dtype: DType, b_col_dtype: DType,
    Similarity: def(
        NDArray[a_row_dtype], NDArray[a_col_dtype],
        NDArray[b_row_dtype], NDArray[b_col_dtype], Int, Int,
    ) raises -> Float64,
](
    a: Tuple[NDArray[a_row_dtype], NDArray[a_col_dtype]],
    b: Tuple[NDArray[b_row_dtype], NDArray[b_col_dtype]],
    similarity: Similarity, *, same_grid: Bool = False,
) raises -> Float64:
    ref a_rows = a[0]
    ref a_columns = a[1]
    ref b_rows = b[0]
    ref b_columns = b[1]
    _check_membership(a_rows)
    _check_membership(a_columns)
    _check_membership(b_rows)
    _check_membership(b_columns)
    var a_count = a_rows.shape[0]
    var b_count = b_rows.shape[0]
    if a_count != a_columns.shape[0] or b_count != b_columns.shape[0]:
        raise Error("ValueError: row and column memberships must have equal bicluster counts")
    if same_grid and (
        a_rows.shape[1] != b_rows.shape[1] or a_columns.shape[1] != b_columns.shape[1]
    ):
        raise Error("ValueError: Jaccard biclusters must describe the same grid")
    var transpose = a_count > b_count
    var large_count = max(a_count, b_count)
    var similarities = zeros[DType.float64](Shape(min(a_count, b_count), large_count))
    var largest: Float64 = 0.0
    for i in range(a_count):
        for j in range(b_count):
            var value = similarity(a_rows, a_columns, b_rows, b_columns, i, j)
            if isnan(value) or value == inf[DType.float64]():
                raise Error("ValueError: bicluster similarity contains invalid values")
            if isfinite(value):
                largest = max(largest, abs(value))
            var offset = j * a_count + i if transpose else i * b_count + j
            similarities.unsafe_set(offset, value)
    # Leave headroom for potential differences when callback scores are large.
    var cost_scale = 1.0
    if largest > 1e300 / Float64(large_count):
        cost_scale = 0.25 / Float64(large_count)
    return _assignment_score(similarities, cost_scale)
