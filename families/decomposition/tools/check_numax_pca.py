"""Build the opt-in static Numax backend without changing shared dependencies.

Numax and NuMojo come from the locked pixi environment.
"""
import sys
from family import ROOT, ASSEMBLY, run, working_lock


def build(*, pca_tests=True):
    lock = working_lock(ROOT / "DEPENDENCIES.json")
    consumer = ROOT / "builds/numax-consumer"
    consumer.mkdir(parents=True, exist_ok=True)
    run(sys.executable, ASSEMBLY / "tools/assemble_family.py", "--consumer", consumer,
        "--lock", lock, "--output", consumer / "builds/deps")
    staging = consumer / "builds/deps"
    includes = ["-I", str(staging),
                "-I", str(ROOT / "backends/numax"), "-I", str(ROOT / "tests/pca"),
                "-I", str(ROOT / "tests/support")]
    run("mojo", "precompile", staging / "moxie", *includes,
        "-o", ROOT / "builds/moxie-numax-pca.mojoc")
    if not pca_tests: return
    for source in sorted((ROOT / "tests/numax_pca").glob("*.mojo")) + [ROOT / "examples/numax_pca.mojo"]:
        run("mojo", "build", "-O3", "--fp-mode=contract=off", *includes, source,
            "-o", ROOT / "builds" / ("numax_pca_" + source.stem))


if __name__ == "__main__":
    action = sys.argv[1]
    build()
    if action == "test": run(ROOT / "builds/numax_pca_static_contracts")
    elif action == "parity": run(sys.executable, ROOT / "tests/pca/parity.py", "--numax")
    elif action == "start": run(ROOT / "builds/numax_pca_numax_pca")
    elif action != "build": raise ValueError(action)
