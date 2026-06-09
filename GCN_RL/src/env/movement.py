"""
movement.py

Low-level movement and geometry utilities for the GymForager environment.

This module provides:
    1. Boundary handling
    2. Collision checking
    3. Friction-zone effects
    4. Standard prey movement
    5. Predator movement
    6. Direction-vector computation relative to the agent

These functions are called by `step.py` and define the geometric and physical
rules that govern how the agent and prey move in the environment.
"""

import math

import jax
import jax.numpy as jnp

from .constants import (
    SIZE,
    RADIUS,
    SEG_DEG,
    DIST_FACTOR,
    NPC_FRICTION,
)


# ---------------------------------------------------------------------
# Basic geometry
# ---------------------------------------------------------------------

def check_boundary(
    pos_x: jnp.ndarray,
    pos_y: jnp.ndarray,
    obs_size,
    size: int = SIZE,
):
    """
    Clip an object's position so that it remains inside the environment.

    Args:
        pos_x:
            Proposed x-position.
        pos_y:
            Proposed y-position.
        obs_size:
            Observation or canvas size, typically (height, width, channels)
            or (height, width).
        size:
            Object half-size or radius margin used for clipping.

    Returns:
        Clipped (pos_x, pos_y).
    """
    pos_x = jnp.clip(pos_x, size, obs_size[1] - size)
    pos_y = jnp.clip(pos_y, size, obs_size[0] - size)
    return pos_x, pos_y


def check_collistion(
    agent_pos,
    prey_pos,
):
    """
    Check whether the agent collides with a prey / object.

    Args:
        agent_pos:
            Tuple or array containing agent position as (y, x).
        prey_pos:
            Array containing prey state, where the first two entries are (y, x).

    Returns:
        Boolean collision indicator.
    """
    agent_pos = jnp.array([agent_pos[1], agent_pos[0]])
    prey_pos = jnp.array([prey_pos[1], prey_pos[0]])

    # Distance threshold uses the agent radius and prey half-size.
    dist = jnp.linalg.norm(agent_pos - prey_pos) - 2
    return jnp.where(dist <= RADIUS + SIZE / 2, True, False)


def select_cost(
    cost_grid: jnp.ndarray,
    x_pixels: jnp.ndarray,
    y_pixels: jnp.ndarray,
):
    """
    Read the movement cost at a candidate pixel location.

    Args:
        cost_grid:
            Precomputed spatial cost grid.
        x_pixels:
            Candidate x-coordinate.
        y_pixels:
            Candidate y-coordinate.

    Returns:
        Scalar movement cost at the selected location.
    """
    return cost_grid[y_pixels][x_pixels]


def change_friction(
    friction_state: jnp.ndarray,
    current_pos,
    add_friction_scale: float = 0.0,
):
    """
    Compute the friction modifier induced by friction zones.

    Args:
        friction_state:
            Array describing friction zones.
        current_pos:
            Current object position as (y, x).
        add_friction_scale:
            Optional additional friction offset.

    Returns:
        Friction value associated with the current position.
    """
    zones = friction_state
    current_y, current_x = current_pos
    friction = 0.0

    for z in range(zones.shape[0]):
        y_s, y_e, x_s, x_e, z_scale = zones[z]

        in_zone_x = (current_x >= x_s) & (current_x <= x_e)
        in_zone_y = (current_y >= y_s) & (current_y <= y_e)

        add_friction = jnp.where(
            z_scale > 0.0,
            add_friction_scale,
            -add_friction_scale,
        )

        friction = jnp.where(
            in_zone_x & in_zone_y,
            z_scale + add_friction,
            friction,
        )

    return friction


# ---------------------------------------------------------------------
# Standard prey movement
# ---------------------------------------------------------------------

def update_position(
    vector: jnp.ndarray,
    cost_grid: jnp.ndarray,
    prey: jnp.ndarray,
    player_position,
    friction_state,
    other_prey_position,
    obs_shape
):
    """
    Update the position of a standard prey.

    The prey evaluates multiple candidate movement directions obtained by
    rotating its movement vector. The next movement direction is selected
    according to a combination of:
        - spatial cost grid
        - distance from the player
        - optional distance from the nearest other prey

    Args:
        vector:
            Base movement vector.
        cost_grid:
            Spatial movement cost grid.
        prey:
            Current prey state.
        player_position:
            Current player position as (x, y).
        friction_state:
            Friction-zone state.
        other_prey_position:
            Position of the nearest other prey, if present.
        obs_shape:
            Observation size.

    Returns:
        Updated prey state:
            [y, x, reward/speed, index, vy, vx]
    """
    current_y = prey[0]
    current_x = prey[1]
    prey_vel = prey[2]
    prey_idx = prey[3]

    mod_vector = jnp.empty((SEG_DEG, 2))
    temp_pos = jnp.zeros((SEG_DEG, 2), dtype=int)
    cost = jnp.zeros((SEG_DEG, 1))
    dist_player_cost = jnp.zeros((SEG_DEG, 1))
    dist_to_player = jnp.zeros((SEG_DEG, 1))
    dist_other_prey_cost = jnp.zeros((SEG_DEG, 1))

    # Evaluate candidate directions by rotating the base vector.
    for mod in range(SEG_DEG):
        theta = (mod + 1) * (360.0 / SEG_DEG)

        rotation_matrix = jnp.array([
            [math.cos(math.radians(theta)), -math.sin(math.radians(theta))],
            [math.sin(math.radians(theta)),  math.cos(math.radians(theta))],
        ])

        mod_vector = mod_vector.at[mod].set(vector @ rotation_matrix)

        temp_pos = temp_pos.at[mod].set(
            jnp.array([
                jnp.floor(current_x + mod_vector[mod][0]),
                jnp.floor(current_y + mod_vector[mod][1]),
            ])
        )

        # Encourage prey to move away from the player.
        distance = jnp.sqrt(
            (player_position[0] - temp_pos[mod][0]) ** 2
            + (player_position[1] - temp_pos[mod][1]) ** 2
        )
        dist_to_player = dist_to_player.at[mod].set(distance)
        dist_player_cost = dist_player_cost.at[mod].set(-dist_to_player[mod] + 1.0)

        # Spatial cost from environment.
        cost = cost.at[mod].set(
            select_cost(cost_grid, temp_pos[mod][0], temp_pos[mod][1])
        )

        # Optional cost relative to the nearest other prey.
        if other_prey_position is not None:
            dist_other_prey = jnp.sqrt(
                (other_prey_position[0] - temp_pos[mod][0]) ** 2
                + (other_prey_position[1] - temp_pos[mod][1]) ** 2
            )
            dist_other_prey_cost = dist_other_prey_cost.at[mod].set(-dist_other_prey)

    # Normalize player-distance cost.
    dist_player_cost = DIST_FACTOR * (
        (dist_player_cost - jnp.min(dist_player_cost))
        / (jnp.max(dist_player_cost) - jnp.min(dist_player_cost))
    )

    if other_prey_position is not None:
        dist_other_prey_cost = DIST_FACTOR * (
            (dist_other_prey_cost - jnp.min(dist_other_prey_cost))
            / (jnp.max(dist_player_cost) - jnp.min(dist_player_cost))
        )
        final_cost = cost + dist_player_cost + dist_other_prey_cost
    else:
        final_cost = cost + dist_player_cost

    # Choose the movement direction with minimum total cost.
    min_cost = jnp.argmin(final_cost)

    # Apply friction.
    if friction_state is not None:
        friction = change_friction(friction_state, (current_y, current_x), 0.5)
        next_x = current_x + (mod_vector[min_cost][0] * (1 - (NPC_FRICTION + friction)))
        next_y = current_y + (mod_vector[min_cost][1] * (1 - (NPC_FRICTION + friction)))
    else:
        next_x = current_x + (mod_vector[min_cost][0] * (1 - NPC_FRICTION))
        next_y = current_y + (mod_vector[min_cost][1] * (1 - NPC_FRICTION))

    next_x, next_y = check_boundary(next_x, next_y, obs_shape)

    # Velocity is defined by the change in position.
    vel_x = next_x - current_x
    vel_y = next_y - current_y

    return jnp.array([next_y, next_x, prey_vel, prey_idx, vel_y, vel_x])


# ---------------------------------------------------------------------
# Predator / penalty-object movement
# ---------------------------------------------------------------------

def update_pred_position(
    prey: jnp.ndarray,
    player_position,
    friction_state,
    prey_weight_x_table,
    prey_weight_y_table,
    obs_shape
):
    """
    Update the position of a predator-like object.

    This object moves toward the player and is typically associated with
    a penalty if captured.

    Args:
        prey:
            Current predator-like object state.
        player_position:
            Current player position as (x, y).
        friction_state:
            Friction-zone state.
        prey_weight_x_table:
            Lookup table for x-axis movement weighting.
        prey_weight_y_table:
            Lookup table for y-axis movement weighting.
        obs_shape:
            Observaton size. 
    Returns:
        Updated object state:
            [y, x, reward/speed, index, vy, vx]
    """
    current_y = prey[0]
    current_x = prey[1]
    prey_vel = prey[2]
    prey_idx = prey[3]

    pos_x = player_position[0]
    pos_y = player_position[1]

    # Unit vector toward the player.
    vector = jnp.array([pos_x - current_x, pos_y - current_y])
    norm = jnp.linalg.norm(vector) + 1e-8
    vector = vector / norm

    # Apply anisotropic scaling because the environment is not square.
    abs_x = jnp.astype(jnp.floor(abs(current_x - pos_x + 1)) + 1, jnp.int16)
    abs_y = jnp.astype(jnp.floor(abs(current_y - pos_y + 1)) + 1, jnp.int16)

    pwx = jnp.take(prey_weight_x_table, abs_x)
    pwy = jnp.take(prey_weight_y_table, abs_y)

    vector = vector.at[0].set(vector[0] * pwx)
    vector = vector.at[1].set(vector[1] * pwy)

    vector = vector * prey_vel

    # Apply friction.
    if friction_state is not None:
        friction = change_friction(friction_state, (current_y, current_x), 0.5)
        next_x = current_x + (vector[0] * (1 - (NPC_FRICTION + friction)))
        next_y = current_y + (vector[1] * (1 - (NPC_FRICTION + friction)))
    else:
        next_x = current_x + (vector[0] * (1 - NPC_FRICTION))
        next_y = current_y + (vector[1] * (1 - NPC_FRICTION))

    next_x, next_y = check_boundary(next_x, next_y, obs_shape)

    vel_x = next_x - current_x
    vel_y = next_y - current_y

    return jnp.array([next_y, next_x, prey_vel, prey_idx, vel_y, vel_x])


# ---------------------------------------------------------------------
# Direction-vector computation
# ---------------------------------------------------------------------

def getVectors(
    pos_x: jnp.ndarray,
    pos_y: jnp.ndarray,
    prey_xy: jnp.ndarray,
    prey_weight_x_table, 
    prey_weight_y_table
):
    """
    Compute the base movement vector for a standard prey.

    The vector is defined relative to the agent position and scaled by:
        - prey speed
        - anisotropic x/y weighting to account for the non-square arena

    Args:
        pos_x:
            Agent x-position.
        pos_y:
            Agent y-position.
        prey_xy:
            Current prey state.
        prey_weight_x_table:
            Lookup table for x-axis movement weighting.
        prey_weight_y_table:
            Lookup table for y-axis movement weighting.

    Returns:
        Base prey movement vector.
    """
    speed = prey_xy[2]
    # Vector from prey to agent, then negated so prey tends to move away.
    vector = jnp.array([pos_x - prey_xy[1], pos_y - prey_xy[0]])
    norm = jnp.linalg.norm(vector) + 1e-8
    vector = vector / norm
    vector = -vector


    # Weight x and y differently because the screen is not square.
    abs_x = jnp.astype(jnp.floor(abs(prey_xy[1] - pos_x + 1)) + 1, jnp.int16)
    abs_y = jnp.astype(jnp.floor(abs(prey_xy[0] - pos_y + 1)) + 1, jnp.int16)

    pwx = jnp.take(prey_weight_x_table, abs_x)
    pwy = jnp.take(prey_weight_y_table, abs_y)

    vector = vector.at[0].set(vector[0] * pwx)
    vector = vector.at[1].set(vector[1] * pwy)

    vector = vector * speed
    return vector