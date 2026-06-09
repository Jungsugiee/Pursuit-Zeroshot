"""
constants.py

Core constants, dataclasses, and precomputed arrays for the GymForager environment.

This module defines:
    1. Environment state and parameter dataclasses
    2. Rendering colors
    3. Geometry and physics constants
    4. Reward and penalty values
    5. Prey / predator velocity settings
    6. Spatial weighting functions
    7. The movement cost grid used by prey dynamics

These values are shared across the environment modules and should be treated
as the canonical configuration for the task.
"""

import math

import chex
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def rev_sigmoid(values, multiplier: float, constant: float) -> jnp.ndarray:
    """
    Compute a reversed sigmoid weighting curve.

    This function is used to generate anisotropic spatial weights for prey
    movement, helping compensate for the non-square environment geometry.

    Args:
        values:
            Sequence of scalar values.
        multiplier:
            Controls the slope of the sigmoid.
        constant:
            Controls the midpoint of the sigmoid.

    Returns:
        Reversed sigmoid-transformed values as a JAX array.
    """
    f = lambda x, a, c: 1.0 / (1.0 + math.exp(-a * (x - c)))
    return jnp.array([f(x, multiplier, constant) for x in values[::-1]])


# ---------------------------------------------------------------------
# Environment state and parameters
# ---------------------------------------------------------------------

@struct.dataclass
class EnvState(environment.EnvState):
    """
    Internal environment state.

    Attributes:
        pos_x:
            Agent x-position.
        pos_y:
            Agent y-position.
        xy_vel:
            Agent velocity vector [vx, vy].
        preys:
            Prey state array. Each row typically stores:
                [y, x, reward, index, vy, vx]
        terminal:
            Whether the episode is terminal.
        time:
            Current time step.
        reward:
            Current accumulated reward.
        change_friction_state:
            Friction-zone information, if enabled.
    """
    pos_x: float
    pos_y: float
    xy_vel: chex.Array
    preys: chex.Array
    terminal: bool
    time: int
    reward: chex.Array
    change_friction_state: chex.Array


@struct.dataclass
class EnvParams(environment.EnvParams):
    """
    Environment parameters.

    Attributes:
        max_steps_in_episode:
            Maximum episode length.
        dist:
            Distance-related parameter used by legacy components.
        max_agent_vel:
            Maximum target speed for the agent.
        obs_shape:
            Observation shape for the current observation mode.
        env_params:
            Legacy compatibility field.
        render_type:
            Legacy rendering mode selector.
        test_position:
            Optional predefined initial state for controlled evaluation.
    """
    max_steps_in_episode: int = 500
    dist: int = 5
    max_agent_vel: float = 220.0

    x_pixels: int = 1280
    y_pixels: int = 720
    obs_shape: tuple = (6, 5)
    env_params: int = 1
    render_type: int = 1
    test_position: chex.Array = None


# ---------------------------------------------------------------------
# Rendering constants
# ---------------------------------------------------------------------

USER_COLORS = jnp.array([255, 248, 10], dtype=jnp.uint8)

PREY_COLORS = jnp.array([
    (255, 248, 10),
    (255, 125, 0),
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
], dtype=jnp.uint8)

PRED_COLORS = jnp.array([216, 200, 135], dtype=jnp.uint8)

ZONE_COLORS = jnp.array([
    (238, 207, 161),
    (170, 212, 229),
], dtype=jnp.uint8)

# Normalized colors for structured (non-image) observations.
COLORS_NORM = jnp.array([1.0, 0.1, 0.3, 0.5, 0.7, 0.9])
CAUGHT_NORM = -0.001


# ---------------------------------------------------------------------
# Environment geometry
# ---------------------------------------------------------------------

# Default image-shaped observation size.
# Y_PIXELS = 720
# X_PIXELS = 1280
# OBS_SHAPE = (Y_PIXELS, X_PIXELS, 3)

# Object sizes
SIZE = 60
RADIUS = SIZE / 2

# Number of angular directions evaluated for prey movement
SEG_DEG = 15


# ---------------------------------------------------------------------
# Agent and prey physics
# ---------------------------------------------------------------------

PLAYER_ACC = 0.01
PLAYER_MAX_SPEED = 220

PLAYER_FRICTION = 0.1
NPC_FRICTION = 0.15

# Standard prey velocities
PREY_VELOCITIES_LOWER = jnp.array([10, 11, 12, 13])
PREY_VELOCITIES_HIGHER = jnp.array([30])

# Predator-like object velocity
PRED_VELOCITIES = jnp.array([4])



# ---------------------------------------------------------------------
# Rewards and penalties
# ---------------------------------------------------------------------

PREY_REWARD = jnp.array([0, 12, 36, 60, 84, 108])

TIME_PENALTY = -0.0001
FINAL_PENALTY = -1.0
CAUGHT_PENALTY = -10


# ---------------------------------------------------------------------
# Task configuration
# ---------------------------------------------------------------------

PREY_NUM = 1
DIST = 30

DIST_FACTOR = 50

# Parameters controlling the prey cost map
COST_GRID_VAL = DIST_FACTOR * 3
CENTER_GRID_VAL = COST_GRID_VAL * 15
CONE_GRID_VAL = DIST_FACTOR * 2


# ---------------------------------------------------------------------
# Spatial weighting for prey movement
# ---------------------------------------------------------------------


def prey_weight_x(x_pixels: int) -> jnp.ndarray:
    axis = np.linspace(1, 10, x_pixels)
    return rev_sigmoid(axis, 2.0, 6.0)


def prey_weight_y(y_pixels: int) -> jnp.ndarray:
    axis = np.linspace(1, 10, y_pixels)
    return rev_sigmoid(axis, 2.0, 6.0)

# ---------------------------------------------------------------------
# Cost grid
# ---------------------------------------------------------------------
def cost_grid(y_pix: int, x_pix: int) -> jnp.ndarray:
    """
    Construct the spatial cost grid used by prey movement.

    The cost grid combines three components:
        1. Boundary / corner costs
        2. A center-related gradient
        3. A directional tilt term

    This implementation is JAX-friendly:
        - no Python loops over image dimensions
        - no NumPy arrays
        - no Python range-based indexing on traced values

    Args:
        y_pix:
            Environment height in pixels.
        x_pix:
            Environment width in pixels.

    Returns:
        A JAX array of shape [y_pix + 1, x_pix + 1].
    """
    y_pixels = y_pix
    x_pixels = x_pix

    # Coordinate grid with 1-based indexing compatibility.
    y = jnp.arange(y_pixels + 1)
    x = jnp.arange(x_pixels + 1)
    xx, yy = jnp.meshgrid(x, y, indexing="xy")

    # --------------------------------------------------
    # Part 1: Boundary and corner costs
    # --------------------------------------------------
    original_cost_grid = jnp.zeros((y_pixels + 1, x_pixels + 1), dtype=jnp.float32)

    # Top / bottom border bands.
    top_bottom_mask = (yy < SIZE) | (yy > (y_pixels - SIZE))

    # Wider corner mask used near top/bottom inner bands.
    corner_x3_mask = (xx <= 2 * SIZE) | (xx >= (x_pixels - 2 * SIZE + 1))

    # Narrower corner mask used in the middle region.
    corner_x2_mask = (xx <= SIZE) | (xx >= (x_pixels - SIZE + 1))

    near_top_inner = (yy >= SIZE + 1) & (yy < 2 * SIZE)
    near_bottom_inner = (yy >= y_pixels - 2 * SIZE) & (yy < y_pixels - SIZE)
    middle_band = ~(top_bottom_mask | near_top_inner | near_bottom_inner)

    boundary_mask = (
        top_bottom_mask
        | ((near_top_inner | near_bottom_inner) & corner_x3_mask)
        | (middle_band & corner_x2_mask)
    )

    original_cost_grid = jnp.where(boundary_mask, COST_GRID_VAL, original_cost_grid)

    # --------------------------------------------------
    # Part 2: Center gradient
    # --------------------------------------------------
    center_grid = (
        x_pixels / 2.0
        - (xx - x_pixels / 2.0) ** 2
        - (yy - y_pixels / 2.0) ** 2
    )

    # Normalize using the interior region [1:, 1:] to match the original logic.
    center_region = center_grid[1:, 1:]
    center_min = jnp.min(center_region)
    center_max = jnp.max(center_region)
    center_denom = jnp.maximum(center_max - center_min, 1e-8)

    center_grid = -CENTER_GRID_VAL * ((center_grid - center_min) / center_denom)

    # --------------------------------------------------
    # Part 3: Directional tilt
    # --------------------------------------------------
    tilt_row = x * CONE_GRID_VAL / jnp.maximum(x_pixels, 1)
    tilt_grid = jnp.broadcast_to(tilt_row[None, :], (y_pixels + 1, x_pixels + 1))

    # --------------------------------------------------
    # Final cost grid
    # --------------------------------------------------
    total_cost_grid = original_cost_grid + center_grid + tilt_grid
    return total_cost_grid.astype(jnp.float32)

# AXIS = np.linspace(1, 10, X_PIXELS)
# PREY_WEIGHT_X = rev_sigmoid(AXIS, 2.0, 6.0)
# PREY_WEIGHT_Y = PREY_WEIGHT_X
# def cost_grid(y_pix: int, x_pix: int) -> jnp.ndarray:
#     """
#     Construct the spatial cost grid used by prey movement.

#     The cost grid combines three components:
#         1. Boundary / corner costs
#         2. A center-related gradient
#         3. A tilt term introducing directional asymmetry

#     This grid is used by prey movement rules to select lower-cost motion
#     directions.

#     Args:
#         y_pix:
#             Environment height in pixels.
#         x_pix:
#             Environment width in pixels.

#     Returns:
#         A JAX array containing the full cost grid.
#     """
#     y_pixels = y_pix
#     x_pixels = x_pix

#     # --------------------------------------------------
#     # Part 1: Boundary and corner costs
#     # --------------------------------------------------
#     # corner_x2 = np.concatenate([
#     #     np.array(range(0, SIZE + 1, 1)),
#     #     np.array(range((1 + x_pixels - SIZE), x_pixels + 1, 1)),
#     # ])
#     # corner_x3 = np.concatenate([
#     #     np.array(range(0, 2 * SIZE + 1, 1)),
#     #     np.array(range((1 + x_pixels - 2 * SIZE), x_pixels + 1, 1)),
#     # ])

#     corner_x2 = np.concatenate([
#         jnp.arange(0, SIZE + 1),
#         jnp.arange(1 + x_pixels - SIZE, x_pixels + 1),
#     ])
#     corner_x3 = np.concatenate([
#         jnp.arange(0, 2 * SIZE + 1),
#         jnp.arange(1 + x_pixels - 2 * SIZE, x_pixels + 1),
#     ])

#     original_cost_grid = np.zeros((y_pixels + 1, x_pixels + 1))

#     for y in range(1, y_pixels + 1):
#         if y < SIZE or y > y_pixels - SIZE:
#             original_cost_grid[y][:] = COST_GRID_VAL
#         elif SIZE + 1 <= y < 2 * SIZE:
#             original_cost_grid[y][corner_x3] = COST_GRID_VAL
#         elif y_pixels - 2 * SIZE <= y < y_pixels - SIZE:
#             original_cost_grid[y][corner_x3] = COST_GRID_VAL
#         else:
#             original_cost_grid[y][corner_x2] = COST_GRID_VAL

#     # --------------------------------------------------
#     # Part 2: Center gradient
#     # --------------------------------------------------
#     center_grid = np.zeros((y_pixels + 1, x_pixels + 1))
#     for x in range(1, x_pixels + 1):
#         for y in range(1, y_pixels + 1):
#             center_grid[y][x] = (
#                 x_pixels / 2.0
#                 - (x - x_pixels / 2.0) ** 2
#                 - (y - y_pixels / 2.0) ** 2
#             )

#     center_grid = -CENTER_GRID_VAL * (
#         (center_grid - np.amin(center_grid[1:][1:]))
#         / (np.amax(center_grid[1:][1:]) - np.amin(center_grid[1:][1:]))
#     )

#     # --------------------------------------------------
#     # Part 3: Directional tilt
#     # --------------------------------------------------
#     tilt_grid = np.asarray([
#         [x * CONE_GRID_VAL / x_pixels for x in range(x_pixels + 1)]
#         for _ in range(y_pixels + 1)
#     ])

#     total_cost_grid = original_cost_grid + center_grid + tilt_grid
#     return jnp.asarray(total_cost_grid)