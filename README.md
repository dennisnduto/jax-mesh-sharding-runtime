# JAX Mesh Sharding Runtime

A runnable distributed-systems portfolio repository covering current JAX explicit sharding APIs
and manual SPMD code. It runs on real GPU/TPU devices or on multiple virtual CPU devices for CI.

## Demonstrated concepts

- `jax.Array` placement with `Mesh`, `NamedSharding`, and `PartitionSpec`.
- Batch sharding and replicated parameter PyTrees.
- `jax.jit(..., in_shardings=..., out_shardings=...)`, the current API that subsumes common
  `pjit` usage.
- A legacy `pjit` compatibility example for teams with older codebases.
- `jax.shard_map` with an explicit `lax.psum` collective.
- Addressable shard inspection and global/local shape reporting.
- A compiled training step and an unattended runtime soak check.
- Subprocess tests that force four host CPU devices before JAX initializes.

## Quick start on one machine

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Linux/macOS
XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  python -m jax_mesh_runtime.demo

# PowerShell
$env:XLA_FLAGS="--xla_force_host_platform_device_count=4"
python -m jax_mesh_runtime.demo

pytest -q
```

The environment variable must be set **before importing JAX**.

## Run the unattended runtime check

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  python -m jax_mesh_runtime.soak --steps 250
```

The command prints a JSON summary with device count, initial/final loss, checksum, and shard count.
It exits non-zero if loss or parameters become non-finite.

## API evolution: `pjit` to sharded `jit`

Modern JAX supports `in_shardings` and `out_shardings` directly on `jax.jit`. The optional
`legacy.py` module shows equivalent `jax.experimental.pjit.pjit` construction while containing the
expected deprecation warning. Knowing both matters when reviewing existing distributed JAX
systems.

## Multi-host extension

For real multi-host execution, initialize `jax.distributed` before creating arrays, provide the
same global mesh topology on each process, and feed process-local data with global shape metadata.
This repository deliberately keeps CI single-host and multi-device so it remains reproducible.

This is an independent portfolio project, not an upstream JAX contribution.
