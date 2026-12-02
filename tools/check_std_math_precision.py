"""Flag direct std.math exp and pow imports in production Mojo.

On Mojo 1.2 `std.math.exp` and `pow` are still up to ~3e-10 relative off the
platform libm that NumPy uses (measured on float64); import `exp` and
`pow_float64` from `moxie.utils._libm` instead. `std.math.log` is within 1 ulp since 1.2 and is allowed.
"""

from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OPERATIONS = {"exp", "pow"}
IMPORT = re.compile(
    r"(?m)^[ \t]*from[ \t]+std\.math[ \t]+import[ \t]*"
    r"(\((?:[^)#]|#[^\n]*\n)*\)|[^\n;#]*)"
)

def imported_operations(source: str) -> set[str]:
    operations = set()
    for match in IMPORT.finditer(source):
        imports = re.sub(r"#[^\n]*", "", match[1]).strip("()")
        for item in imports.split(","):
            words = item.split()
            if words and (words[0] in OPERATIONS or words[0] == "*"):
                operations.add(words[0])
    return operations


def production_sources() -> list[str]:
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", "src", "families", "shared"],
        cwd=ROOT,
        text=True,
    )
    return sorted({
        name for name in files.split("\0")
        if name.endswith(".mojo")
        and "src" in PurePosixPath(name).parts[:-1]
        and (ROOT / name).is_file()
    })


def main() -> int:
    diagnostics = []
    for name in production_sources():
        found = imported_operations((ROOT / name).read_text(encoding="utf-8"))
        for operation in sorted(found):
            diagnostics.append(f"{name}: direct std.math import of {operation}")

    if diagnostics:
        print("\n".join(diagnostics), file=sys.stderr)
        return 1
    print("std.math import check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
