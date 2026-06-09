"""
observation.py

Rendering utilities for the GymForager environment.

This module provides functions to convert environment states into visual
representations (RGB images). The rendering is fully JAX-compatible.

Components:
    - draw_agent: render agent as a circular object
    - draw_preys: render prey objects (square or triangle)
    - draw_friction_zone: render friction-modifying zones

All functions operate on a canvas and return an updated canvas.
"""

import jax
import jax.numpy as jnp
from jax import jit
import chex

from .constants import (
    EnvState,
    RADIUS,
    SIZE,
    PREY_COLORS,
    USER_COLORS,
    ZONE_COLORS,
    PRED_COLORS,
)


# ---------------------------------------------------------------------
# Agent rendering
# ---------------------------------------------------------------------

@jit
def draw_agent(canvas: jnp.ndarray, state: EnvState) -> jnp.ndarray:
    """
    Draw the agent as a filled circle on the canvas.

    Args:
        canvas:
            RGB image array.
        state:
            Environment state containing agent position.
    Returns:
        Updated canvas with agent rendered.
    """
    y, x, z = jnp.ogrid[:canvas.shape[0], :canvas.shape[1], :3]
    cy, cx = state.pos_y, state.pos_x

    # Create circular mask centered at (cx, cy)
    mask = (x - cx) ** 2 + (y - cy) ** 2 <= RADIUS ** 2

    # Apply agent color
    canvas = jnp.where(mask, USER_COLORS, canvas)
    return canvas


# ---------------------------------------------------------------------
# Prey rendering helpers
# ---------------------------------------------------------------------

def _is_on_positive_side(p1, p2, x, y):
    """
    Check whether points (x, y) lie on one side of a directed edge (p1 -> p2).

    This is equivalent to checking the sign of the 2D cross product.
    Used for constructing triangular shapes.
    """
    vx, vy = p2[0] - p1[0], p2[1] - p1[1]
    px, py = x - p1[0], y - p1[1]
    return vx * py - vy * px <= 0


def draw_pred(operands):
    """
    Draw predator-like object as a triangle.

    This is used when the prey index indicates a penalty object.
    """
    carry, prey, x, y, z, mask, prey_index_gap = operands
    cy, cx, r, idx, vy, vx = prey

    # Define triangle vertices
    v1 = (cx, cy - SIZE / 2)
    v2 = (cx - SIZE / 2, cy + SIZE / 2)
    v3 = (cx + SIZE / 2, cy + SIZE / 2)

    # Compute triangle mask using half-plane tests
    mask1 = _is_on_positive_side(v1, v2, x, y)
    mask2 = _is_on_positive_side(v2, v3, x, y)
    mask3 = _is_on_positive_side(v3, v1, x, y)

    triangle_mask = jnp.logical_and(mask1, jnp.logical_and(mask2, mask3))

    # Apply predator color
    carry = jnp.where(triangle_mask, PRED_COLORS, carry)
    return carry


def draw_prey_square(operands):
    """
    Draw standard prey as a square.

    Color is determined by prey index.
    """
    carry, prey, x, y, z, mask, prey_index_gap = operands
    cy, cx, r, idx, vy, vx = prey

    prey_colors = PREY_COLORS.at[r - prey_index_gap].get()

    mask_x = (x >= cx - SIZE / 2) & (x < cx + SIZE / 2)
    mask_y = (y >= cy - SIZE / 2) & (y < cy + SIZE / 2)

    carry = jnp.where(jnp.logical_and(mask_x, mask_y), prey_colors, carry)
    return carry


# ---------------------------------------------------------------------
# Prey rendering
# ---------------------------------------------------------------------

@jit
def draw_preys(
    canvas: jnp.ndarray,
    preys: chex.Array,
    prey_index_gap: int
) -> jnp.ndarray:
    """
    Draw all prey objects on the canvas.

    Prey types:
        - Positive reward index -> square prey
        - Non-positive index -> triangular predator

    Args:
        canvas:
            RGB image array.
        preys:
            Array of prey states.
        prey_index_gap:
            Index value according to prey's speed. 

    Returns:
        Updated canvas with all prey rendered.
    """
    y, x, z = jnp.ogrid[:canvas.shape[0], :canvas.shape[1], :3]
    mask = jnp.zeros_like(canvas)

    def draw_prey(carry, prey):
        operands = (carry, prey, x, y, z, mask, prey_index_gap)

        cy, cx, r, idx, vy, vx = prey
        reward_idx = r - prey_index_gap

        carry = jax.lax.cond(
            reward_idx > 0,
            draw_prey_square,
            draw_pred,
            operands,
        )
        return carry, prey

    mask_preys, _ = jax.lax.scan(draw_prey, mask, preys)

    # Combine prey rendering with existing canvas
    new_canvas = jnp.where(mask_preys, mask_preys, canvas)
    return new_canvas


# ---------------------------------------------------------------------
# Friction zone rendering
# ---------------------------------------------------------------------

@jit
def draw_friction_zone(
    canvas: jnp.ndarray,
    zones: jnp.ndarray,
) -> jnp.ndarray:
    """
    Draw friction-modifying zones.

    Each zone is rendered as a rectangle with a color indicating
    whether it increases or decreases friction.

    Args:
        canvas:
            RGB image array.
        zones:
            Array of zone definitions.

    Returns:
        Updated canvas with friction zones rendered.
    """
    y, x, z = jnp.ogrid[:canvas.shape[0], :canvas.shape[1], :3]
    mask = jnp.zeros_like(canvas)

    def draw_zone(carry, zone):
        y_start, y_end, x_start, x_end, z_scale = zone

        # Choose color based on friction sign
        zone_index = jnp.where(z_scale < 0, 1, 0)
        zone_color = ZONE_COLORS.at[zone_index].get()

        mask_x = (x >= x_start) & (x < x_end)
        mask_y = (y >= y_start) & (y < y_end)

        carry = jnp.where(jnp.logical_and(mask_x, mask_y), zone_color, carry)
        return carry, zone

    mask_zones, _ = jax.lax.scan(draw_zone, mask, zones)

    # Overlay zones on canvas
    new_canvas = jnp.where(canvas != 0.0, canvas, mask_zones)
    return new_canvas