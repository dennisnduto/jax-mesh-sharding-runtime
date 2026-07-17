"""Human-readable multi-device demonstration."""

from __future__ import annotations

import json

import jax

from .selfcheck import run


def main() -> None:
    if len(jax.devices()) < 2:
        raise SystemExit(
            "Only one JAX device is visible. Restart with "
            "XLA_FLAGS=--xla_force_host_platform_device_count=4 set before Python starts."
        )
    print(json.dumps(run(steps=25), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
