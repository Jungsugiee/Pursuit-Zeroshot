"""
step.py

Core environment transition logic for the GymForager environment.

This module implements:
    1. Agent dynamics:
        - action normalization
        - velocity update
        - friction
        - boundary handling

    2. Prey dynamics:
        - prey / predator-specific movement
        - optional interaction with neighboring prey
        - collision detection with the agent
        - reward and termination updates

This file is called by `env.py` during each environment step and therefore
defines the main state-transition logic of the task.
"""

from typing import Tuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .constants import (
    EnvState,
    EnvParams,
    RADIUS,
    PREY_REWARD,
    PLAYER_ACC,
    PLAYER_FRICTION,
    CAUGHT_PENALTY,
)
from .movement import (
    check_boundary,
    getVectors,
    update_position,
    check_collistion,
    change_friction,
    update_pred_position,
)


# ---------------------------------------------------------------------
# Agent dynamics
# ---------------------------------------------------------------------

def step_agent(
    action: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
) -> EnvState:
    """
    Update the agent state for one time step.

    The agent action is first constrained to a unit circle, then converted into
    a target velocity. The actual velocity is updated smoothly toward this target
    using a fixed acceleration factor. Friction is then applied, followed by
    clipping and boundary handling.

    Args:
        action:
            Continuous 2D action vector.
        state:
            Current environment state.
        params:
            Environment parameters.

    Returns:
        Updated environment state with new agent position and velocity.
    """
    action_x, action_y = constrain_to_circle(action)
    obs_shape = (params.y_pixels, params.x_pixels)
    # Current velocity.
    vel = state.xy_vel

    # Convert normalized action into target velocity.
    target_velocity_x = action_x * params.max_agent_vel
    target_velocity_y = action_y * params.max_agent_vel

    # Smoothly accelerate / decelerate toward the target velocity.
    vel_x = vel[0] + PLAYER_ACC * (target_velocity_x - vel[0])
    vel_y = vel[1] + PLAYER_ACC * (target_velocity_y - vel[1])

    # Apply friction. Additional friction can be introduced by friction zones.
    if state.change_friction_state is not None:
        friction = change_friction(
            state.change_friction_state,
            (state.pos_y, state.pos_x),
        )
        vel_x *= (1 - (PLAYER_FRICTION + friction))
        vel_y *= (1 - (PLAYER_FRICTION + friction))
    else:
        vel_x *= (1 - PLAYER_FRICTION)
        vel_y *= (1 - PLAYER_FRICTION)

    # Limit agent speed.
    vel_x = jnp.clip(vel_x, -22.0, 22.0)
    vel_y = jnp.clip(vel_y, -22.0, 22.0)

    # Update position.
    pos_x = state.pos_x + vel_x
    pos_y = state.pos_y + vel_y

    # Use integer pixel coordinates.
    pos_x = jnp.around(pos_x)
    pos_y = jnp.around(pos_y)

    # Keep the agent within environment boundaries.
    pos_x, pos_y = check_boundary(pos_x, pos_y, obs_shape, size=RADIUS)

    return state.replace(
        pos_x=pos_x,
        pos_y=pos_y,
        xy_vel=jnp.array([vel_x, vel_y]),
    )


def constrain_to_circle(
    action: jnp.ndarray,
    radius: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Constrain a 2D action vector to lie within a circle of a given radius.

    Args:
        action:
            2D action vector.
        radius:
            Maximum allowed norm.

    Returns:
        x, y:
            Rescaled action components.
    """
    x = action[0]
    y = action[1]

    distance = jnp.sqrt(jnp.square(x) + jnp.square(y))
    scale = jnp.where(distance > radius, radius / distance, 1.0)

    x = x * scale
    y = y * scale
    return x, y


# ---------------------------------------------------------------------
# Prey / predator transition helpers
# ---------------------------------------------------------------------

def update_position_prey(
    operands,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Update the position of a standard prey.

    Standard prey movement depends on:
        - agent position
        - environment cost grid
        - optional friction zones
        - nearest neighboring prey (if present)

    Args:
        operands:
            Tuple containing state, prey, params, cost_grid, nearby prey position,
            and reward index.

    Returns:
        next_position:
            Updated prey state.
        prey_reward:
            Reward associated with capturing this prey.
    """
    state, prey, params, cost_grid, closed_prey_pos, reward_idx, prey_weight_x_table, prey_weight_y_table = operands
    obs_shape = (params.y_pixels, params.x_pixels)
    vector = getVectors(state.pos_x, state.pos_y, prey, prey_weight_x_table, prey_weight_y_table)
    next_position = update_position(
        vector,
        cost_grid,
        prey,
        (state.pos_x, state.pos_y),
        state.change_friction_state,
        closed_prey_pos,
        obs_shape
    )

    prey_reward = PREY_REWARD.at[reward_idx].get()
    return next_position, prey_reward


def update_position_pred(
    operands,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Update the position of a predator-like prey / penalty object.

    This branch is used when the prey index indicates a penalty object rather
    than a reward-bearing prey.

    Args:
        operands:
            Tuple containing state, prey, params, cost_grid, nearby prey position,
            and reward index.

    Returns:
        next_position:
            Updated predator-like object state.
        pred_reward:
            Penalty associated with capture.
    """
    state, prey, params, cost_grid, closed_prey_pos, reward_idx, prey_weight_x_table, prey_weight_y_table = operands
    obs_shape = (params.y_pixels, params.x_pixels)
    next_position = update_pred_position(
        prey,
        (state.pos_x, state.pos_y),
        state.change_friction_state,
        prey_weight_x_table,
        prey_weight_y_table,
        obs_shape
    )
    pred_reward = jnp.array(CAUGHT_PENALTY)
    return next_position, pred_reward


# ---------------------------------------------------------------------
# Prey dynamics
# ---------------------------------------------------------------------

def step_preys(
    state: EnvState,
    cost_grid: jnp.ndarray,
    params: EnvParams,
    prey_num: int,
    prey_weight_x_table: jnp.ndarray, 
    prey_weight_y_table: jnp.ndarray,
    prey_index_gap: int,
) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """
    Update all prey for one environment step.

    For each prey:
        1. Compute the next position
        2. Check collision with the agent
        3. Update cumulative reward
        4. Update termination flag if any prey is captured

    Args:
        state:
            Current environment state.
        cost_grid:
            Environment cost grid.
        params:
            Environment parameters.
        prey_num:
            Number of prey.
        prey_weight_x_table:
            Lookup table for x-axis movement weighting.
        prey_weight_y_table:
            Lookup table for y-axis movement weighting.
        prey_index_gap:
            Index value according to prey's speed.
    Returns:
        updated_state:
            State with updated prey positions and reward.
        reward:
            Updated cumulative reward.
        done:
            Boolean terminal flag indicating whether any prey was captured.
    """
    preys = state.preys
    reward = state.reward
    done = 0
    
    # Pre-compute pairwise prey distances when multiple prey are present.
    if prey_num > 1:
        prey_positions = jnp.column_stack([preys[:, 0], preys[:, 1]])
        diff = prey_positions[:, None, :] - prey_positions[None, :, :]
        distances = jnp.sqrt(jnp.sum(diff**2, axis=-1))

    for prey_id in range(preys.shape[0]):
        prey = preys[prey_id]

        # Identify the closest neighboring prey if multiple prey exist.
        if prey_num > 1:
            dist_prey = distances[prey_id]
            closed_prey_id = find_closest_other_prey_index(dist_prey)
            closed_prey_pos = preys[closed_prey_id]
        else:
            closed_prey_pos = None

        reward_idx = prey[2] - prey_index_gap
        operands = (state, prey, params, cost_grid, closed_prey_pos, reward_idx, prey_weight_x_table, prey_weight_y_table)

        # Positive reward_idx -> normal prey
        # Non-positive reward_idx -> predator / penalty object
        next_position, prey_reward = jax.lax.cond(
            reward_idx > 0,
            update_position_prey,
            update_position_pred,
            operands,
        )

        preys = preys.at[prey_id].set(next_position)

        # Check whether the agent collides with the updated prey position.
        collision = check_collistion((state.pos_y, state.pos_x), next_position)

        # Add reward (or penalty) only if collision occurs.
        reward += jax.lax.select(
            collision,
            jnp.array(prey_reward),
            jnp.array(0),
        )

        # Episode terminates if at least one prey / object is captured.
        done += jax.lax.select(collision, True, False)

    updated_state = state.replace(preys=preys, reward=reward)
    return updated_state, reward, jnp.bool_(done > 0)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def find_closest_other_prey_index(distance: jnp.ndarray) -> jnp.ndarray:
    """
    Return the index of the closest other prey.

    Args:
        distance:
            Vector of distances from one prey to all prey.

    Returns:
        Index of the closest other prey.
    """
    min_val = jnp.min(distance)
    masked_arr = jnp.where(distance == min_val, jnp.inf, distance)

    second_val = jnp.min(masked_arr)
    second_index = jnp.argmax(jnp.where(distance == second_val, distance, 0.0))
    return second_index