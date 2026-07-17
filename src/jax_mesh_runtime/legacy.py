"""Compatibility example for legacy code that still constructs ``pjit`` callables."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from jax.experimental.pjit import pjit


def legacy_pjit(
    function: Callable,
    *,
    in_shardings: Any,
    out_shardings: Any,
) -> Callable:
    """Build a pjit callable while making the deprecation explicit to callers."""

    warnings.warn(
        "jax.experimental.pjit.pjit is deprecated in current JAX; prefer jax.jit with "
        "in_shardings/out_shardings for new code",
        DeprecationWarning,
        stacklevel=2,
    )
    return pjit(function, in_shardings=in_shardings, out_shardings=out_shardings)
