# SPDX-License-Identifier: BSD-3-Clause
"""Read labeled documents from the parity fixture."""

from numojo import Item, NDArray, Shape

comptime Documents = List[String]
comptime Labels = NDArray[DType.int64]


def load_documents(path: String) raises -> Tuple[Documents, Labels]:
    var content: String
    with open(path, "r") as source:
        content = source.read()
    var documents = Documents()
    var targets = List[Int64]()
    for line in content.split("\n"):
        if line == "":
            continue
        var fields = line.split("\t")
        if len(fields) != 2:
            raise Error("Expected a label and document separated by a tab")
        targets.append(Int64(atol(fields[0])))
        documents.append(String(fields[1]))
    var labels = Labels(Shape(len(targets)))
    for i in range(len(targets)):
        labels[Item(i)] = targets[i]
    return (documents^, labels^)
