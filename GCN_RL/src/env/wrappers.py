"""
wrappers.py

Utility wrappers for the GymForager environment.

This module provides lightweight Gymnax-compatible wrappers used for:
    1. clipping continuous actions to valid ranges

These wrappers are optional and can be composed around the base environment.
"""

from functools import partial
from typing import Optional, Tuple, Union

import chex
import jax
import jax.numpy as jnp
from gymnax.environments import environment


class GymnaxWrapper:
    """
    Base wrapper class for Gymnax environments.

    This wrapper forwards unknown attribute access to the wrapped environment,
    allowing subclasses to override only selected methods (e.g., reset or step).
    """

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        """Forward attribute access to the wrapped environment."""
        return getattr(self._env, name)


class ClipAction2Dim(GymnaxWrapper):
    """
    Clip a 2D continuous action to the valid range [-1, 1] per dimension.

    This wrapper is useful when policies may produce actions outside the
    expected environment range.
    """

    def __init__(self, env):
        super().__init__(env)
        self.low_1 = -1.0
        self.high_1 = 1.0
        self.low_2 = -1.0
        self.high_2 = 1.0

    def step(
        self,
        key: chex.PRNGKey,
        state,
        action: chex.Array,
        params: Optional[environment.EnvParams] = None,
    ):
        """
        Clip the 2D action and forward the step call to the wrapped environment.

        Args:
            key:
                JAX random key.
            state:
                Current environment state.
            action:
                Two-dimensional continuous action.
            params:
                Optional environment parameters.

        Returns:
            Standard Gymnax step output from the wrapped environment.
        """
        action_x = jnp.clip(action[0], self.low_1, self.high_1)
        action_y = jnp.clip(action[1], self.low_2, self.high_2)

        clipped_action = jnp.array([action_x, action_y], dtype=jnp.float32)
        return self._env.step(key, state, clipped_action, params)

