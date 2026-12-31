#!/usr/bin/env python
"""Compare a freshly recomputed ``results/summary.json`` with the committed one.

Usage (after ``mpc reproduce``): python scripts/check_reproduction.py [tolerance]

The committed version is read with ``git show HEAD:results/summary.json``. Numbers must agree
within an absolute tolerance (default 1e-6, to allow for different library builds); every
other value must be identical. Exit code 1 lists the paths that differ.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def compare(a: Any, b: Any, tol: float, path: str, out: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(f"{path}/{key}: missing on one side")
            else:
                compare(a[key], b[key], tol, f"{path}/{key}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                compare(x, y, tol, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, int | float) and isinstance(b, int | float):
        if abs(float(a) - float(b)) > tol:
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")


def main() -> int:
    tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
    committed = json.loads(
        subprocess.run(
            ["git", "show", "HEAD:results/summary.json"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout
    )
    fresh = json.loads((ROOT / "results" / "summary.json").read_text())
    out: list[str] = []
    compare(committed, fresh, tol, "", out)
    if out:
        print(f"{len(out)} differences beyond {tol:g}:")
        for line in out[:50]:
            print("  " + line)
        return 1
    print(f"summary.json reproduced within {tol:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
