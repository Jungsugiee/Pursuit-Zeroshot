"""
spawn.py

Initialization utilities for the GymForager environment.

This module provides functions for:
    1. Sampling the initial positions of the agent and prey
    2. Assigning prey values / speeds depending on task condition
    3. Generating friction-modifying zones
    4. Optionally adjusting sampled positions to satisfy distance constraints

These functions are called during environment reset.
"""

from typing import Tuple

import chex
import jax
import jax.numpy as jnp

from .constants import (
    SIZE,
    PREY_VELOCITIES_HIGHER,
    PREY_VELOCITIES_LOWER,
    PRED_VELOCITIES,
)


# ---------------------------------------------------------------------
# Initial position sampling
# ---------------------------------------------------------------------

def sample_coordinates_jnp(
    key: chex.PRNGKey,
    grid_shape: tuple,
    prey_num: int,
    prey_speeds: jnp.ndarray,
    task_type: str = "normal",
) -> Tuple[jnp.ndarray, jnp.ndarray, chex.Array]:
    """
    Sample initial positions for the agent and prey.

    The agent and prey are placed at randomly sampled pixel coordinates.
    Prey values / speeds are sampled according to the curriculum condition.

    task type modes:
        - "normal": all preys 
        - "faster": making one of the preys higher velocities than agent. 
        - "pred": making one of the preys the predoator. 

    Args:
        key:
            JAX random key.
        grid_shape:
            Shape of the observation grid.
        prey_num:
            Number of prey objects.
        prey_speeds:
            List of prey's max speed. 
        task_type:
            Task condition.

    Returns:
        pos_x:
            Initial x-position of the agent.
        pos_y:
            Initial y-position of the agent.
        preys:
            Array of prey states with columns:
                [y, x, value_or_speed, index, vy, vx]
    """
    key, key_pos_x, key_pos_y, key_values, key_idx = jax.random.split(key, 5)

    # Candidate coordinates exclude the outer boundary margin.
    grid_height = jnp.arange(SIZE, grid_shape[0] - SIZE)
    grid_width = jnp.arange(SIZE, grid_shape[1] - SIZE)

    # Sample one position for the agent and `prey_num` positions for prey.
    all_pos_y = jax.random.choice(
        key_pos_y,
        grid_height,
        shape=(prey_num + 1,),
        replace=False,
    )
    all_pos_x = jax.random.choice(
        key_pos_x,
        grid_width,
        shape=(prey_num + 1,),
        replace=False,
    )

    # Sample prey value / speed according to curriculum condition.
    if task_type == "uncatch":
        preys_val1 = jax.random.choice(
            key_values,
            PREY_VELOCITIES_LOWER,
            shape=(prey_num - 1,),
            replace=True,
        )
        preys_val2 = jax.random.choice(
            key_values,
            PREY_VELOCITIES_HIGHER,
            shape=(1,),
            replace=True,
        )
        preys_val = jnp.concatenate([preys_val1, preys_val2])

    elif task_type == "pred":
        preys_val1 = jax.random.choice(
            key_values,
            prey_speeds,
            shape=(prey_num - 1,),
            replace=True,
        )
        pred_val = jax.random.choice(
            key_values,
            PRED_VELOCITIES,
            shape=(1,),
            replace=True,
        )
        preys_val = jnp.concatenate([preys_val1, pred_val])

    else:
        preys_val = jax.random.choice(
            key_values,
            prey_speeds,
            shape=(prey_num,),
            replace=True,
        )

    # Assign unique prey indices.
    preys_idx = jax.random.choice(
        key_idx,
        jnp.arange(1, 6),
        shape=(prey_num,),
        replace=False,
    )

    # First sampled position is assigned to the agent.
    pos_x = all_pos_x[0]
    pos_y = all_pos_y[0]

    # Remaining sampled positions are assigned to prey.
    preys_x = all_pos_x[1:]
    preys_y = all_pos_y[1:]

    # Initial prey velocities are zero.
    preys = jnp.column_stack(
        [
            preys_y,
            preys_x,
            preys_val,
            preys_idx,
            jnp.zeros(prey_num, dtype=int),
            jnp.zeros(prey_num, dtype=int),
        ]
    )

    return pos_x.astype(jnp.float32), pos_y.astype(jnp.float32), preys


# ---------------------------------------------------------------------
# Friction zone sampling
# ---------------------------------------------------------------------

def sample_change_friction_zone(
    key: chex.PRNGKey,
    grid_shape: tuple,
    friction_scale: int,
) -> chex.Array:
    """
    Generate friction-modifying zones.

    The current implementation creates a single zone covering the entire arena.
    The zone stores:
        [y_start, y_end, x_start, x_end, friction_scale]

    Args:
        key:
            JAX random key. Included for API consistency.
        grid_shape:
            Observation size.
        friction_scale:
            Friction modifier applied in the zone.

    Returns:
        zones:
            Array describing friction zones.
    """
    # Current implementation: a single zone spanning the whole environment.
    zone_pos_y = jnp.array([0])
    zone_pos_x = jnp.array([0])
    zone_pos_y_end = jnp.array([grid_shape[0]])
    zone_pos_x_end = jnp.array([grid_shape[1]])

    zones = jnp.column_stack(
        [
            zone_pos_y,
            zone_pos_y_end,
            zone_pos_x,
            zone_pos_x_end,
            friction_scale,
        ]
    )
    return zones


# ---------------------------------------------------------------------
# Optional position adjustment
# ---------------------------------------------------------------------

def adjust_vectors(
    vectors: chex.Array,
    min_distance: float,
    max_iter: int = 100,
    tol: float = 1e-5,
) -> chex.Array:
    """
    Iteratively adjust a set of points so that pairwise distances exceed
    a minimum threshold.

    This function can be used to reduce overlap between initial positions.

    Args:
        vectors:
            Array of point coordinates.
        min_distance:
            Minimum allowed pairwise distance.
        max_iter:
            Maximum number of adjustment iterations.
        tol:
            Early stopping threshold based on adjustment magnitude.

    Returns:
        y_coords:
            Adjusted y-coordinates.
        x_coords:
            Adjusted x-coordinates.
    """
    # Ensure the array is numeric and suitable for pairwise arithmetic.
    points = vectors.astype(jnp.int32)
    n_points = points.shape[0]
    iteration = jnp.array(0, dtype=jnp.int32)

    init_state = ((points, iteration), jnp.array(0, dtype=jnp.int32))

    def body_fun(state):
        (points, iteration), _ = state

        # Compute pairwise differences and Euclidean distances.
        diff = points[:, None, :] - points[None, :, :]
        distances = jnp.sqrt(jnp.sum(diff**2, axis=-1))

        # Consider only unique pairs (i < j).
        mask = jnp.triu(jnp.ones_like(distances, dtype=bool), k=1)
        close_mask = mask & (distances < min_distance) & (distances > 0)

        # Adjustment magnitude for each close pair.
        delta = (min_distance - distances) * close_mask

        safe_distances = jnp.where(distances == 0, 1.0, distances)
        unit_vectors = diff / jnp.expand_dims(safe_distances, axis=-1)

        i_idx, j_idx = jnp.triu_indices(n_points, k=1)
        delta_pairs = delta[i_idx, j_idx]
        unit_pairs = unit_vectors[i_idx, j_idx, :]

        # Push close points away from each other.
        adjustments_i = delta_pairs[:, None] * unit_pairs
        adjustments_j = -delta_pairs[:, None] * unit_pairs

        adjustments = jnp.zeros_like(points)
        adjustments = adjustments.at[i_idx].add(adjustments_i)
        adjustments = adjustments.at[j_idx].add(adjustments_j)

        max_adjustment = jnp.max(jnp.abs(adjustments))
        new_points = points + adjustments
        new_iteration = iteration + 1

        return ((new_points, new_iteration), max_adjustment)

    def cond_fun(state):
        ((_, iteration), max_adj) = state
        return jnp.logical_and(iteration < max_iter, max_adj >= tol)

    final_state = jax.lax.while_loop(cond_fun, body_fun, init_state)
    final_points, _ = final_state[0]

    return final_points[:, 0], final_points[:, 1]