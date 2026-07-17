import jax
import jax.numpy as jnp

from jax_mesh_runtime.arrays import replicate_tree, shard_report
from jax_mesh_runtime.mesh import create_data_mesh


def test_single_device_mesh_and_replication_work():
    mesh = create_data_mesh(device_count=1)
    tree = {"x": jnp.arange(4, dtype=jnp.float32)}
    placed = replicate_tree(tree, mesh)
    assert isinstance(placed["x"], jax.Array)
    assert len(shard_report(placed["x"])) == 1
