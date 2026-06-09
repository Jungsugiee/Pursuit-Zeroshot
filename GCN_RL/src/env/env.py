"""
GymForager Environment (JAX / Gymnax compatible)

This environment implements a multi-prey foraging task where an agent navigates
a 2D space to capture prey under optional friction constraints.

Core pipeline:
    reset()  -> initialize state (spawn agent + prey)
    step()   -> apply agent + prey dynamics
    get_obs()-> convert state to observation

Modular components:
    - step.py        : environment dynamics (agent + prey updates)
    - observation.py : observation construction
    - movement.py    : motion physics
    - spawn.py       : initialization logic

State variables:
    - agent position (pos_x, pos_y)
    - agent velocity (xy_vel)
    - prey states (positions, velocities, indices)
    - time step
    - terminal flag

Observation:
    Depends on obs_type:
        0: RGB image
        1: structured normalized state (default)

Action:
    Continuous 2D vector in [-1, 1]

Reward:
    - Capturing prey (from step_preys)
    - Time penalty per step
    - Final penalty if max steps reached
"""

from typing import Any, Tuple, Dict, Optional
import chex
import jax
import jax.numpy as jnp
from jax import lax
from gymnax.environments import environment
from gymnax.environments import spaces

from .constants import (
    EnvState, EnvParams, cost_grid, prey_weight_x, prey_weight_y,
    PREY_NUM,
    FINAL_PENALTY, TIME_PENALTY,
    COLORS_NORM, CAUGHT_NORM
)
from .spawn import sample_coordinates_jnp, sample_change_friction_zone
from .step import step_agent, step_preys
from .observation import draw_agent, draw_preys, draw_friction_zone

import numpy as np


OBS_TYPE = {
    "rgb_array": 0,
    "random_array": 1,
}


class GymForager(environment.Environment[EnvState, EnvParams]):
    """
    JAX-compatible foraging environment.

    The agent moves in a 2D grid and attempts to capture prey.
    Optional friction zones can modify movement dynamics.

    Parameters
    ----------
    prey_num : int
        Number of prey in the environment.
    obs_type_key : str
        Observation type ("rgb_array", "random_array").
    compared_test : int
        If enabled, uses predefined test positions.
    friction : float
        If !=0, enables friction zones.
    task_type : str
        Change the type of task to "uncatchable" or "predator".
    x_pixels : int
        Size of x 
    y_pixels : int
        Size of y
    prey_slowest_speed: int
        slowest prey's max speed.
    """

    def __init__(
        self,
        prey_num: int = PREY_NUM,
        obs_type_key: str = "random_array",
        compared_test: int = 0,
        friction: int = 0,
        task_type: str = "normal",
        x_pixels: int = 1920, 
        y_pixels: int = 1080,
        prey_slowest_speed: int = 10
    ):
        super().__init__()

        self.action_size = 2
        self.obs_type = OBS_TYPE[obs_type_key]
        self.prey_num = prey_num
        self.task_type = task_type
        self.compared_test = compared_test
        self.friction = friction
        self.x_pixels = x_pixels
        self.y_pixels = y_pixels
        self.cost_grid = cost_grid(y_pixels, x_pixels)
        self.prey_weight_x_table = prey_weight_x(x_pixels)
        self.prey_weight_y_table = prey_weight_y(y_pixels)
        self.prey_speeds = jnp.arange(prey_slowest_speed, prey_slowest_speed + 5)
        self.prey_index_gap = jnp.min(prey_slowest_speed) - 1

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    @property
    def default_params(self) -> EnvParams:
        """Return default environment parameters."""
        env_params = EnvParams(
            x_pixels=self.x_pixels,
            y_pixels=self.y_pixels
        )
        self.obs_shape = env_params.obs_shape
        return env_params
        
    def reset_env(
        self,
        key: chex.PRNGKey,
        params: EnvParams,
    ) -> Tuple[chex.Array, EnvState]:
        """
        Initialize environment state.

        Returns
        -------
        obs : Array
            Initial observation.
        state : EnvState
            Internal environment state.
        """
        if self.compared_test:
            agent_x, agent_y, preys, xy_vel = params.test_position
            agent_x = agent_x.at[0].get()
            agent_y = agent_y.at[0].get()
        else:
            grid_shape = (self.y_pixels, self.x_pixels)
            agent_x, agent_y, preys = sample_coordinates_jnp(
                key, grid_shape, self.prey_num, self.prey_speeds, self.task_type
            )
            xy_vel = jnp.zeros(2)

        zones = (
            sample_change_friction_zone(key, (self.y_pixels, self.x_pixels), self.friction)
            if self.friction != 0 else None
        )

        state = EnvState(
            pos_x=agent_x,
            pos_y=agent_y,
            xy_vel=xy_vel,
            preys=preys,
            time=0,
            terminal=False,
            reward=jnp.zeros(1),
            change_friction_state=zones,
        )

        obs = self.get_obs(state, params, key=key)
        return obs, state

    def step_env(
        self,
        key: chex.PRNGKey,
        state: EnvState,
        action: jax.Array,
        params: EnvParams,
    ) -> Tuple[chex.Array, EnvState, jnp.ndarray, jnp.ndarray, Dict]:
        """
        Perform one environment step.

        Pipeline:
            1. Update agent position
            2. Update prey positions and compute reward
            3. Update time and terminal condition

        Returns
        -------
        obs : Array
        state : EnvState
        reward : float
        done : bool
        info : dict
        """

        # --- Dynamics ---
        state = step_agent(action, state, params)
        state, reward, done = step_preys(
            state, self.cost_grid, params, self.prey_num, self.prey_weight_x_table, self.prey_weight_y_table, self.prey_index_gap
        )

        state = state.replace(time=state.time + 1, terminal=done, reward=reward)

        # --- Terminal check ---
        terminal, reward = self.is_terminal(state, params)
        state = state.replace(terminal=terminal, reward=reward)

        obs = self.get_obs(state, params, key=key)

        return (
            lax.stop_gradient(obs),
            lax.stop_gradient(state),
            jnp.squeeze(reward),
            terminal,
            {},
        )

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def get_obs(
        self,
        state: EnvState,
        params: Optional[EnvParams] = None,
        key=None,
    ) -> chex.Array:
        """
        Convert state into observation.

        Observation types:
            0: RGB image
            1: structured normalized vector
        """

        if self.obs_type == 0:
            obs = jnp.zeros((self.y_pixels, self.x_pixels, 3), dtype=jnp.uint8)
            if self.friction != 0:
                obs = draw_friction_zone(obs, state.change_friction_state)
            obs = draw_agent(obs, state)
            obs = draw_preys(obs, state.preys, self.prey_index_gap)

        elif self.obs_type == 1:
            key, _ = jax.random.split(key)
            obs = jnp.zeros(self.obs_shape)

            agent_color = COLORS_NORM[0]
            agent_xy = jnp.array([
                state.pos_y / self.y_pixels,
                state.pos_x / self.x_pixels,
                agent_color,
                (state.xy_vel[1] / 22.0 + 1) / 2,
                (state.xy_vel[0] / 22.0 + 1) / 2,
            ])
            obs = obs.at[0].set(agent_xy)

            def draw_info(obs, prey):
                cy, cx, r, idx, vy, vx = prey
                prey_color = jax.lax.cond(
                    r - self.prey_index_gap > 0,
                    lambda _: COLORS_NORM[r - self.prey_index_gap],
                    lambda _: CAUGHT_NORM,
                    operand=None,
                )
                obs = obs.at[idx].set([
                    cy / self.y_pixels,
                    cx / self.x_pixels,
                    prey_color,
                    (vy / r + 1) / 2,
                    (vx / r + 1) / 2,
                ])
                return obs, None

            obs, _ = jax.lax.scan(draw_info, obs, state.preys)

        return obs

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def is_terminal(
        self,
        state: EnvState,
        params: EnvParams,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Check termination condition."""
        done_steps = state.time == params.max_steps_in_episode
        reward = jnp.where(
            done_steps,
            state.reward + FINAL_PENALTY,
            state.reward + TIME_PENALTY,
        )
        return jnp.logical_or(done_steps, state.terminal), reward

    def action_space(self, params: Optional[EnvParams] = None) -> spaces.Box:
        return spaces.Box(
            low=jnp.array([-1, -1], dtype=jnp.float32),
            high=jnp.array([1, 1], dtype=jnp.float32),
            shape=(2,),
            dtype=jnp.float32,
        )

    def observation_space(self, params: EnvParams) -> spaces.Box:
        return spaces.Box(0, 1, self.obs_shape)

    def render(self, state: EnvState, params: EnvParams) -> np.ndarray:
        """Render environment as RGB image."""
        img = jnp.zeros((self.y_pixels, self.x_pixels, 3), dtype=jnp.uint8)
        if self.friction:
            img = draw_friction_zone(img, state.change_friction_state)
        img = draw_agent(img, state)
        img = draw_preys(img, state.preys)
        return np.asarray(img, dtype=np.uint8)

    @property
    def name(self) -> str:
        return "ForagerEnv"

    def num_actions(self) -> int:
        return self.action_size