"""A small MLP used to exercise explicit input/output sharding contracts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

Params = dict[str, dict[str, jax.Array]]


def init_mlp(
    key: jax.Array,
    input_size: int,
    hidden_size: int,
    output_size: int,
) -> Params:
    first_key, second_key = jax.random.split(key)
    return {
        "layer1": {
            "weight": jax.random.normal(first_key, (input_size, hidden_size))
            / jnp.sqrt(input_size),
            "bias": jnp.zeros((hidden_size,), dtype=jnp.float32),
        },
        "layer2": {
            "weight": jax.random.normal(second_key, (hidden_size, output_size))
            / jnp.sqrt(hidden_size),
            "bias": jnp.zeros((output_size,), dtype=jnp.float32),
        },
    }


def predict(params: Params, features: jax.Array) -> jax.Array:
    hidden = jax.nn.gelu(features @ params["layer1"]["weight"] + params["layer1"]["bias"])
    return hidden @ params["layer2"]["weight"] + params["layer2"]["bias"]


def mse_loss(params: Params, features: jax.Array, targets: jax.Array) -> jax.Array:
    return jnp.mean((predict(params, features) - targets) ** 2)


def _tree_of(value: Any, template: Any) -> Any:
    return jax.tree_util.tree_map(lambda _leaf: value, template)


def make_train_step(
    mesh: Mesh,
    params_template: Params,
    *,
    learning_rate: float = 1e-2,
    axis_name: str = "data",
) -> Callable[[Params, jax.Array, jax.Array], tuple[Params, jax.Array]]:
    """Compile a step with replicated parameters and a sharded leading batch axis."""

    replicated = NamedSharding(mesh, P())
    batch = NamedSharding(mesh, P(axis_name, None))
    params_shardings = _tree_of(replicated, params_template)

    def step(params, features, targets):
        loss, gradients = jax.value_and_grad(mse_loss)(params, features, targets)
        updated = jax.tree_util.tree_map(
            lambda parameter, gradient: parameter - learning_rate * gradient,
            params,
            gradients,
        )
        return updated, loss

    return jax.jit(
        step,
        in_shardings=(params_shardings, batch, batch),
        out_shardings=(params_shardings, replicated),
    )
