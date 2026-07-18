"""Manual SPMD operation with an explicit collective."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P


def global_mean(array: jax.Array, mesh: Mesh, *, axis_name: str = "data") -> jax.Array:
    """Compute a global mean from per-device blocks using two all-reduce sums."""

    def local_program(block):
        local_sum = jnp.sum(block)
        local_count = jnp.asarray(block.size, dtype=jnp.float32)
        total_sum = jax.lax.psum(local_sum, axis_name)
        total_count = jax.lax.psum(local_count, axis_name)
        return total_sum / total_count

    mapped = jax.shard_map(
        local_program,
        mesh=mesh,
        in_specs=P(axis_name, None),
        out_specs=P(),
    )
    return mapped(array)
