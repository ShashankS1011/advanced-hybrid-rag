from __future__ import annotations

import argparse
import json
import sys

from .batch1 import CHECKS as B1
from .batch2 import CHECKS as B2
from .batch3 import CHECKS as B3
from .batch4 import CHECKS as B4
from .batch5 import CHECKS as B5

ALL = {**B1, **B2, **B3, **B4, **B5}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run practical quality gates")
    parser.add_argument("checks", nargs="*", help="Check names. Omit to run all 25.")
    parser.add_argument("--json", action="store_true", help="Print JSON")
    args = parser.parse_args(argv)
    names = args.checks or list(ALL)
    unknown = [n for n in names if n not in ALL]
    if unknown:
        parser.error("unknown checks: " + ", ".join(unknown))
    results = []
    for name in names:
        try:
            results.append(ALL[name]())
        except Exception as exc:
            results.append({"check": name, "passed": False, "metrics": {}, "findings": [str(exc)]})
    if args.json:
        print(json.dumps({"passed": all(r["passed"] for r in results), "results": results}, indent=2, default=str))
    else:
        for item in results:
            print(("PASS" if item["passed"] else "FAIL"), item["check"], item["findings"])
        print(f"{sum(r['passed'] for r in results)}/{len(results)} checks passed")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
