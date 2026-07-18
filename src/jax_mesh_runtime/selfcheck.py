"""Machine-readable multi-device correctness check."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from .arrays import put_batch, replicate_tree, shard_report
from .mesh import create_data_mesh
from .model import init_mlp, make_train_step
from .shard_map_ops import global_mean


def run(steps: int = 10) -> dict[str, object]:
    mesh = create_data_mesh()
    device_count = mesh.size
    batch_size = 8 * device_count

    features_host = jnp.linspace(-1.0, 1.0, batch_size * 4, dtype=jnp.float32).reshape(
        batch_size, 4
    )
    true_weight = jnp.array(
        [[0.5, -0.2], [0.1, 0.3], [-0.4, 0.7], [0.2, -0.1]], dtype=jnp.float32
    )
    targets_host = features_host @ true_weight

    features = put_batch(features_host, mesh)
    targets = put_batch(targets_host, mesh)
    params_host = init_mlp(jax.random.key(0), 4, 8, 2)
    params = replicate_tree(params_host, mesh)
    step = make_train_step(mesh, params_host, learning_rate=0.03)

    losses = []
    for _ in range(steps):
        params, loss = step(params, features, targets)
        losses.append(float(loss))

    manual_mean = float(global_mean(features, mesh))
    reference_mean = float(jnp.mean(features_host))
    checksum = float(
        sum(jnp.sum(leaf) for leaf in jax.tree_util.tree_leaves(params))
    )
    finite = all(jnp.isfinite(leaf).all() for leaf in jax.tree_util.tree_leaves(params))
    finite = bool(finite and jnp.isfinite(jnp.asarray(losses)).all())

    # Confirm that outputs are committed to the expected replicated sharding.
    replicated = NamedSharding(mesh, P())
    sharding_ok = all(leaf.sharding.is_equivalent_to(replicated, leaf.ndim)
                      for leaf in jax.tree_util.tree_leaves(params))

    return {
        "jax_version": jax.__version__,
        "platform": jax.default_backend(),
        "device_count": device_count,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "parameter_checksum": checksum,
        "finite": finite,
        "sharding_ok": bool(sharding_ok),
        "manual_mean": manual_mean,
        "reference_mean": reference_mean,
        "addressable_shards": len(shard_report(features)),
    }


def main() -> None:
    summary = run()
    print(json.dumps(summary, sort_keys=True))
    if not summary["finite"] or not summary["sharding_ok"]:
        raise SystemExit(1)
    if abs(summary["manual_mean"] - summary["reference_mean"]) > 1e-6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
