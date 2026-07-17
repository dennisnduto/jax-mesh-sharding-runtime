"""Mesh construction with clear validation errors."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import numpy as np
from jax.sharding import Mesh


def create_data_mesh(
    device_count: int | None = None,
    *,
    axis_name: str = "data",
    devices: Sequence[jax.Device] | None = None,
) -> Mesh:
    """Create a one-dimensional device mesh."""

    available = list(jax.devices() if devices is None else devices)
    requested = len(available) if device_count is None else device_count
    if requested < 1:
        raise ValueError("device_count must be at least one")
    if requested > len(available):
        raise ValueError(
            f"requested {requested} devices, but JAX exposes only {len(available)}; "
            "set XLA_FLAGS before importing JAX or install an accelerator build"
        )
    return Mesh(np.asarray(available[:requested]), (axis_name,))
