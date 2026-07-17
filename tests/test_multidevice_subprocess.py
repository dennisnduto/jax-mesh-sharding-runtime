import json
import os
import subprocess
import sys


def test_four_device_runtime_selfcheck():
    environment = os.environ.copy()
    existing = environment.get("XLA_FLAGS", "").strip()
    flag = "--xla_force_host_platform_device_count=4"
    environment["XLA_FLAGS"] = f"{existing} {flag}".strip()

    completed = subprocess.run(
        [sys.executable, "-m", "jax_mesh_runtime.selfcheck"],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    summary = json.loads(completed.stdout.strip().splitlines()[-1])
    assert summary["device_count"] == 4
    assert summary["addressable_shards"] == 4
    assert summary["finite"] is True
    assert summary["sharding_ok"] is True
    assert abs(summary["manual_mean"] - summary["reference_mean"]) < 1e-6
