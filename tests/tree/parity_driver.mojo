from std.sys import argv
from balsa import save
from moxie.tree import export_treelite
from moxie.tree._classes import BaseDecisionTree
from estimator_parity_driver import CheckpointWriter, run_suite


@fieldwise_init
struct TreeliteCheckpoints(CheckpointWriter):
    var directory: String

    def write[classifier: Bool, extra: Bool](
        self, tree: BaseDecisionTree[classifier, extra], tag: Int, case_id: Int,
    ) raises:
        var path = self.directory + "/" + String(tag) + "_" + String(case_id) + ".tl"
        save(export_treelite(tree), path)


def main() raises:
    run_suite(TreeliteCheckpoints(String(argv()[1])))
