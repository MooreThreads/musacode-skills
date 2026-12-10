"""Compare module resolution without importing the module under investigation."""

import argparse
import json
import os
import subprocess
import sys


PROBE = """
import importlib.util
import json
import sys

def describe(name):
    spec = importlib.util.find_spec(name)
    if spec is None:
        return None
    return {"origin": spec.origin, "locations": list(spec.submodule_search_locations or ())}

print(json.dumps({
    "executable": sys.executable,
    "modules": {name: describe(name) for name in sys.argv[1:]},
}))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="+", help="Top-level module names only")
    args = parser.parse_args()
    if any(not module.isidentifier() for module in args.modules):
        parser.error("only top-level module names are supported")

    without_pythonpath = os.environ.copy()
    without_pythonpath.pop("PYTHONPATH", None)
    variants = (
        ("as_invoked", [], None),
        ("no_user_site", ["-s"], None),
        ("no_user_site_or_pythonpath", ["-s"], without_pythonpath),
    )
    reports = {}
    for label, flags, env in variants:
        command = [sys.executable, "-B", *flags, "-c", PROBE, *args.modules]
        task = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True, timeout=15)
        task.check_returncode()
        reports[label] = json.loads(task.stdout)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
