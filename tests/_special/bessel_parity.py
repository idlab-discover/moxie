"""Compare native bessel_kv / bessel_kv_scaled with scipy.special.kv / kve and mpmath."""
import json
import math
import subprocess
import mpmath
import numpy as np
from scipy.special import kv, kve
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "builds/tests/_special"

TOLERANCE = 1e-13  # relative vs SciPy (AMOS), for |value| in [1e-300, 1e300]
EXACT_TOLERANCE = 2e-14  # relative vs 40-digit mpmath besselk
mpmath.mp.dps = 40


def grid():
    orders = [0.0, 0.1, 0.5, 1.0, 1.5, 2.5, 3.7, 10.0, 25.3, 50.0]
    for base in (0.5, 1.0, 1.5, 2.0, 2.5, 7.0, 7.5):
        orders += [base - 1e-9, base + 1e-9, base - 1e-4, base + 1e-4]
    orders += [-o for o in (0.3, 1.5, 2.5, 7.25)]
    xs = list(np.logspace(-8, 2.8, 97)) + [1.999999, 2.0, 2.000001, 700.0, 705.0, 720.0]
    for nu in orders:
        for x in xs:
            yield float(nu), float(x)


def main():
    cases = list(grid())
    path = BUILD / "bessel-cases.txt"
    path.write_text("".join(f"{nu!r} {x!r}\n" for nu, x in cases))
    proc = subprocess.run([str(BUILD / "bessel_driver"), str(path)], text=True,
                          capture_output=True, check=True)
    rows = [tuple(map(float, line.split())) for line in proc.stdout.splitlines()]
    assert len(rows) == len(cases), (len(rows), len(cases))
    worst = {"kv": (0.0, None), "kve": (0.0, None), "kv_vs_mpmath": (0.0, None),
             "scipy_kv_vs_mpmath": (0.0, None)}
    compared = 0
    for (nu, x), (native_kv, native_kve) in zip(cases, rows):
        for name, native, reference in (("kv", native_kv, kv(nu, x)), ("kve", native_kve, kve(nu, x))):
            reference = float(reference)
            if math.isinf(reference) or reference == 0.0 or not (1e-300 <= abs(reference) <= 1e300):
                # Overflow/underflow: both must agree on the limiting class.
                assert (math.isinf(native) and math.isinf(reference)) or abs(native) <= 1e-290 or \
                    abs(native - reference) <= 1e-13 * abs(reference), (name, nu, x, native, reference)
                continue
            rel = abs(native - reference) / abs(reference)
            compared += 1
            if rel > worst[name][0]:
                worst[name] = (rel, (nu, x, native, reference))
            assert rel <= TOLERANCE, (name, nu, x, native, reference, rel)
            if name == "kv":
                exact = float(mpmath.besselk(nu, x))
                for key, value in (("kv_vs_mpmath", native), ("scipy_kv_vs_mpmath", reference)):
                    err = abs(value - exact) / abs(exact)
                    if err > worst[key][0]:
                        worst[key] = (err, (nu, x, value, exact))
                assert abs(native - exact) <= EXACT_TOLERANCE * abs(exact), (nu, x, native, exact)
    record = {"cases": len(cases), "finite_comparisons": compared, "tolerance": TOLERANCE, "exact_tolerance": EXACT_TOLERANCE,
              "max_relative_error": {k: v[0] for k, v in worst.items()},
              "worst_case": {k: v[1] for k, v in worst.items()}}
    (BUILD / "bessel-parity.json").write_text(json.dumps(record, indent=2))
    print(f"PASS {len(cases)} K_nu cases ({compared} finite comparisons) against SciPy kv/kve; "
          f"max relative error kv={worst['kv'][0]:.2e}, kve={worst['kve'][0]:.2e}; vs mpmath "
          f"native={worst['kv_vs_mpmath'][0]:.2e}, scipy={worst['scipy_kv_vs_mpmath'][0]:.2e}")


if __name__ == "__main__":
    main()
