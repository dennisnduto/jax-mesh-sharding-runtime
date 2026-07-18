"""Creation and inspection of globally shaped jax.Array values."""

from __future__ import annotations

from typing import Any

import jax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P


def put_batch(value: Any, mesh: Mesh, *, axis_name: str = "data") -> jax.Array:
    """Shard the leading batch dimension over a mesh axis."""

    return jax.device_put(value, NamedSharding(mesh, P(axis_name, None)))


def replicate_tree(tree: Any, mesh: Mesh) -> Any:
    """Replicate every leaf in a PyTree on all devices in ``mesh``."""

    sharding = NamedSharding(mesh, P())
    return jax.tree_util.tree_map(lambda leaf: jax.device_put(leaf, sharding), tree)


def shard_report(array: jax.Array) -> list[dict[str, object]]:
    """Return JSON-serializable addressable shard metadata."""

    report = []
    for shard in array.addressable_shards:
        report.append(
            {
                "device": str(shard.device),
                "index": repr(shard.index),
                "local_shape": tuple(shard.data.shape),
                "dtype": str(shard.data.dtype),
            }
        )
    return report
