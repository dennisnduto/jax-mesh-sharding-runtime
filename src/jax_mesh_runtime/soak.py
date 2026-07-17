"""Extended unattended runtime check."""

from __future__ import annotations

import argparse
import json

from .selfcheck import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()
    if args.steps < 1:
        raise SystemExit("--steps must be positive")

    summary = run(steps=args.steps)
    summary["steps"] = args.steps
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["finite"] or not summary["sharding_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
