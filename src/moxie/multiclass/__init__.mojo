"""Multiclass meta-estimators (sklearn.multiclass). See docs/multiclass.md."""

from moxie.multiclass._binary_adapter import BinaryAdapter
from moxie.multiclass._contracts import (
    MulticlassClassifier,
    MulticlassDecision,
    MulticlassProbability,
    PairwiseInput,
    pairwise_input,
)
from moxie.multiclass._labels import StringLabels
from moxie.multiclass._ovo import OneVsOneClassifier, OneVsOneParams
from moxie.multiclass._ovr import BinaryComponent, OneVsRestClassifier, OneVsRestParams
from moxie.multiclass._output_code import OutputCodeClassifier, OutputCodeParams
from moxie.utils.multiclass import StringTarget
