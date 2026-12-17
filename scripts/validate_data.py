"""Validate the raw dataset; exits with code 1 if any check fails.

    python scripts/validate_data.py [--data data/raw]
"""
import argparse
import sys

from supplygraph.validate import validate

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", default="data/raw")
results = validate(p.parse_args().data)
for name, ok, detail in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
failed = sum(not ok for _, ok, _ in results)
print(f"\n{len(results) - failed}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
