"""Print global and local shapes for a sharded batch."""

import json

import jax.numpy as jnp

from jax_mesh_runtime import create_data_mesh, put_batch, shard_report

mesh = create_data_mesh()
value = put_batch(jnp.arange(mesh.size * 16, dtype=jnp.float32).reshape(mesh.size * 4, 4), mesh)
print(f"Global shape: {value.shape}")
print(f"Sharding: {value.sharding}")
print(json.dumps(shard_report(value), indent=2))
