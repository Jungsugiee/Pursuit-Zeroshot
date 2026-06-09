from __future__ import annotations

import random
import scipy.io
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

def load_monkey_dataset(mat_path: str | Path, data_key: str = "data") -> np.ndarray:
    """
    Load one monkey dataset from a MATLAB .mat file.

    Parameters
    ----------
    mat_path : str or Path
        Path to the .mat file.
    data_key : str, optional
        Key used to access the trajectory array. Defaults to "data".

    Returns
    -------
    np.ndarray
        Monkey trajectory array extracted from the .mat file.
    """
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"Monkey dataset not found: {mat_path}")

    mat = scipy.io.loadmat(mat_path)
    if data_key not in mat:
        raise KeyError(f"Key '{data_key}' not found in {mat_path}")

    return mat[data_key][0]


def load_monkey_pair(
    home_dir: str | Path,
    *,
    h_filename: str = "[H]all_prey_pac_data.mat",
    k_filename: str = "[K]all_prey_pac_data.mat",
    data_key: str = "data",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the H and K monkey datasets.

    Parameters
    ----------
    home_dir : str or Path
        Root directory containing the monkey data files.
    h_filename : str, optional
        Filename for the H dataset.
    k_filename : str, optional
        Filename for the K dataset.
    data_key : str, optional
        Key used to access the trajectory array in the .mat files.

    Returns
    -------
    tuple of np.ndarray
        (h_data, k_data)
    """
    home_dir = Path(home_dir)

    h_data = load_monkey_dataset(home_dir / h_filename, data_key=data_key)
    k_data = load_monkey_dataset(home_dir / k_filename, data_key=data_key)

    return h_data, k_data

def sample_random_timesteps(
    episodes: Sequence[np.ndarray],
    time_gap: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample one valid timestep from each episode and return the sampled state,
    the future state after `time_gap`, and the agent velocity at the sampled step.

    Parameters
    ----------
    episodes : sequence of np.ndarray
        Episode trajectories.
    time_gap : int, optional
        Number of timesteps between the sampled state and the future target
        state. Defaults to 1.
    rng : np.random.Generator, optional
        NumPy random generator for reproducible sampling. If None, a new
        generator is created.

    Returns
    -------
    tuple of np.ndarray
        sampled_states :
            One sampled state per episode.
        future_states :
            State at `sampled_index + time_gap` for each sampled episode.
        xy_velocity :
            Agent velocity estimated from the sampled step and previous step.
    """
    if rng is None:
        rng = np.random.default_rng()

    sampled_states = []
    future_states = []
    xy_velocity = []

    for episode in episodes:
        if episode.shape[0] <= time_gap + 1:
            continue

        sample_idx = int(rng.integers(1, episode.shape[0] - time_gap))

        sampled_states.append(episode[sample_idx])
        future_states.append(episode[sample_idx + time_gap])

        # Assumes the first two values correspond to the agent x/y coordinates.
        vel_xy = episode[sample_idx][:2] - episode[sample_idx - 1][:2]
        xy_velocity.append(vel_xy)

    return (
        np.asarray(sampled_states).squeeze(),
        np.asarray(future_states).squeeze(),
        np.asarray(xy_velocity).squeeze(),
    )


def classify_monkey_episodes_by_task(
    episodes: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Classify monkey episodes into task groups based on the final two columns.

    Task labels follow the original convention:
    - prey10 : one-prey task
    - prey11 : two-prey task
    - prey12 : prey + predator task

    Parameters
    ----------
    episodes : sequence of np.ndarray
        Input monkey episode trajectories.

    Returns
    -------
    tuple of lists
        prey10_episodes, prey11_episodes, prey12_episodes
    """
    prey10_episodes: list[np.ndarray] = []
    prey11_episodes: list[np.ndarray] = []
    prey12_episodes: list[np.ndarray] = []

    for episode in episodes:
        last_col_mean = episode[:, -1].mean()
        second_last_col_mean = episode[:, -2].mean()

        # One-prey task
        if np.isclose(last_col_mean, 0.0) and np.isclose(second_last_col_mean, 1.0):
            prey10_episodes.append(episode)

        # Prey + predator task
        elif np.isclose(last_col_mean, 2.0) and np.isclose(second_last_col_mean, 1.0):
            prey12_episodes.append(episode)

        # Two-prey task
        elif np.isclose(last_col_mean, 1.0) and np.isclose(second_last_col_mean, 1.0):
            prey11_episodes.append(episode)

    return prey10_episodes, prey11_episodes, prey12_episodes


def sample_monkey_tasks(
    episodes: Sequence[np.ndarray],
    sample_size: int = 20,
    return_mode: int = 1,
    time_gap: int = 1,
    seed: int = 44,
):
    """
    Classify monkey episodes by task and optionally sample a fixed number of
    episodes from each task.

    Parameters
    ----------
    episodes : sequence of np.ndarray
        Input monkey trajectories.
    sample_size : int, optional
        Number of episodes to sample from each relevant task. If 0, return all
        classified episodes without sampling. Defaults to 20.
    return_mode : int, optional
        Output mode:
        - 1: return sampled states, future states, and velocities
        - 2: return sampled full episodes
        Defaults to 1.
    time_gap : int, optional
        Future timestep gap for state prediction. Defaults to 1.
    seed : int, optional
        Random seed for reproducible sampling. Defaults to 44.

    Returns
    -------
    Depends on `sample_size` and `return_mode`
        If sample_size > 0 and return_mode == 1:
            sampled prey10 states, future prey10 states, prey10 velocities,
            sampled prey11 states, future prey11 states, prey11 velocities

        If sample_size > 0 and return_mode == 2:
            sampled prey10 episodes, sampled prey11 episodes

        If sample_size == 0:
            all prey10 episodes, all prey11 episodes, all prey12 episodes
    """

    rng = np.random.default_rng(seed)

    prey10_episodes, prey11_episodes, prey12_episodes = classify_monkey_episodes_by_task(
        episodes
    )

    if sample_size == 0:
        return prey10_episodes, prey11_episodes, prey12_episodes

    if len(prey10_episodes) < sample_size or len(prey11_episodes) < sample_size:
        raise ValueError(
            f"Not enough episodes for sampling: "
            f"prey10={len(prey10_episodes)}, prey11={len(prey11_episodes)}, "
            f"requested={sample_size}"
        )

    prey10_indices = rng.choice(len(prey10_episodes), size=sample_size, replace=False)
    prey11_indices = rng.choice(len(prey11_episodes), size=sample_size, replace=False)
    
    sampled_prey10 = [prey10_episodes[i] for i in prey10_indices]
    sampled_prey11 = [prey11_episodes[i] for i in prey11_indices]

    if return_mode == 1:
        prey10_sampled, prey10_future, prey10_vel = sample_random_timesteps(
            sampled_prey10, time_gap=time_gap, rng=rng
        )
        prey11_sampled, prey11_future, prey11_vel = sample_random_timesteps(
            sampled_prey11, time_gap=time_gap, rng=rng
        )

        return (
            prey10_sampled,
            prey10_future,
            prey10_vel,
            prey11_sampled,
            prey11_future,
            prey11_vel,
        )

    if return_mode == 2:
        return sampled_prey10, sampled_prey11

    raise ValueError("return_mode must be either 1 or 2.")

def load_and_sample_monkey_tasks(
    home_dir: str | Path,
    *,
    sample_size: int = 100,
    return_mode: int = 2,
    time_gap: int = 1,
    seed: int = 44,
) -> tuple:
    """
    Load the H and K monkey datasets and sample task-specific episodes.

    Parameters
    ----------
    home_dir : str or Path
        Directory containing the H and K .mat files.
    sample_size : int, optional
        Number of episodes to sample from each task.
    return_mode : int, optional
        Sampling output mode passed to `sample_monkey_tasks`.
    time_gap : int, optional
        Future timestep gap for state sampling.
    seed : int, optional
        Random seed for reproducible sampling.

    Returns
    -------
    tuple
        For return_mode == 2:
            prey10_h, prey11_h, prey10_k, prey11_k

        For return_mode == 1:
            prey10_h_sampled, prey10_h_future, prey10_h_vel,
            prey11_h_sampled, prey11_h_future, prey11_h_vel,
            prey10_k_sampled, prey10_k_future, prey10_k_vel,
            prey11_k_sampled, prey11_k_future, prey11_k_vel
    """
    h_data, k_data = load_monkey_pair(home_dir)

    h_result = sample_monkey_tasks(
        h_data,
        sample_size=sample_size,
        return_mode=return_mode,
        time_gap=time_gap,
        seed=seed,
    )
    k_result = sample_monkey_tasks(
        k_data,
        sample_size=sample_size,
        return_mode=return_mode,
        time_gap=time_gap,
        seed=seed,
    )

    if return_mode == 2:
        prey10_h, prey11_h = h_result
        prey10_k, prey11_k = k_result
        return prey10_h, prey11_h, prey10_k, prey11_k

    return (*h_result, *k_result)