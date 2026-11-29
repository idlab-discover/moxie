# SPDX-License-Identifier: BSD-3-Clause
"""Prepare the pinned 20 Newsgroups corpus for a native parity runner."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import compose_parity_io as io


def load_data():
    source = "sklearn/datasets/_twenty_newsgroups.py"
    io.verify_reference([source])
    dataset = io.load_pinned(source, name="sklearn.datasets._moxie_pinned_newsgroups")
    io.pinned_code(dataset.fetch_20newsgroups, source)
    return dataset.fetch_20newsgroups


def write_documents(path, data):
    # These separators all delimit words under the default token pattern.
    separators = str.maketrans("\t\r\n", "   ")
    with path.open("w", encoding="utf-8") as output:
        for label, document in zip(data.target, data.data, strict=True):
            output.write(f"{label}\t{document.translate(separators)}\n")
