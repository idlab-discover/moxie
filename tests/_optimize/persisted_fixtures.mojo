# Generated from fixtures/problems.json by fixture_modules.py; do not edit.
from numojo import NDArray, Item
comptime fixture_count = 4
def fill_point[dtype: DType](index: Int, mut x: NDArray[dtype]) raises:
    if index == 0:
        x[Item(0)] = 3
        x[Item(1)] = 4
    if index == 1:
        x[Item(0)] = 0
        x[Item(1)] = 0
    if index == 2:
        x[Item(0)] = -1.2
        x[Item(1)] = 1
    if index == 3:
        x[Item(0)] = -1.2
        x[Item(1)] = 1
def fixture_kind(index: Int) -> Int:
    if index == 0:
        return 0
    if index == 1:
        return 0
    if index == 2:
        return 1
    if index == 3:
        return 1
    return -1
