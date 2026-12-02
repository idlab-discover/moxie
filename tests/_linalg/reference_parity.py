"""Check compiled foreign sources against exact analytic fixtures; no Mojo parity claim."""
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'builds/tests/_linalg'  # native drivers, built by `pixi run parity linalg`
ORACLE = ROOT / 'references/mojo-linalg'  # compiled LAPACK/Eigen drivers; docs/utils/linalg-validation.md


def main():
    records = []
    fixtures = json.loads((Path(__file__).resolve().parent / "fixtures/reference.json").read_text())
    target = BUILD/"reference-results"
    target.mkdir(parents=True, exist_ok=True)
    for bits in (32, 64):
        tolerance = 2e-6 if bits == 32 else 2e-14
        for case in fixtures:
            n, rhs = case["n"], case["rhs"]
            data = " ".join(map(str, [bits, n, rhs, *case["a"], *case["b"]])) + "\n"
            stem = f"{bits}-{case['name']}"
            (target / f"{stem}.input").write_text(data)
            for backend in ("lapack", "eigen"):
                output = subprocess.check_output([ORACLE / f"reference-{backend}"], input=data, text=True)
                (target / f"{stem}-{backend}.output").write_text(output)
                tokens = output.split()
                info = int(tokens[0])
                if "failure_index" in case:
                    assert info > 0, (stem, backend, output)
                    if backend == "lapack":
                        assert info == case["failure_index"], (stem, info)
                    assert len(tokens) == 1, "Failed factor must not be serialized"
                else:
                    assert info == 0, (stem, backend, output)
                    values = list(map(float, tokens[1:]))
                    expected = case["factor"] + case["solution"]
                    assert len(values) == len(expected)
                    for actual, want in zip(values, expected):
                        assert math.isclose(actual, want, rel_tol=tolerance, abs_tol=tolerance), (stem, backend, actual, want)
                    factor, solution = values[:n*n], values[n*n:]
                    # Independently reconstruct selected symmetric triangle and A X.
                    for i in range(n):
                        for j in range(n):
                            aij = case["a"][max(i,j)*n+min(i,j)]
                            got = sum(factor[i*n+k]*factor[j*n+k] for k in range(n))
                            assert math.isclose(got, aij, rel_tol=tolerance, abs_tol=tolerance)
                        for col in range(rhs):
                            got = sum(case["a"][max(i,k)*n+min(i,k)] * solution[k*rhs+col] for k in range(n))
                            assert math.isclose(got, case["b"][i*rhs+col], rel_tol=tolerance, abs_tol=tolerance)
                records.append({"fixture":stem, "backend":backend, "info":info})
    (target / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"PASS {len(records)} foreign-reference analytic fixture checks.")


if __name__ == "__main__":
    main()
