from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from scripts.evaluation.pipeline.common.io_utils import save_monkey_affordance_outputs
from scripts.evaluation.pipeline.prediction.utils.monkey_sampling import (
    load_monkey_pair,
    classify_monkey_episodes_by_task,
)
from scripts.evaluation.pipeline.common.math_kinematics import (
    scale_to_minus1_1, euclidean_distance, scale_to_minus1_1
)

# --------------------------------------------------
# Basic geometry and kinematics
# --------------------------------------------------

def get_vel_acc(pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute velocity and acceleration from 2D position trajectories.

    Parameters
    ----------
    pos : np.ndarray
        Position array with shape (T, 2).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Velocity and acceleration arrays, each with shape (T, 2).
    """
    pos = np.asarray(pos, dtype=float)

    vel = np.vstack(
        [
            np.zeros((1, 2), dtype=float),
            np.diff(pos, axis=0),
        ]
    )

    acc = np.vstack(
        [
            np.zeros((1, 2), dtype=float),
            np.diff(vel, axis=0),
        ]
    )

    return vel, acc


# --------------------------------------------------
# Affordance computation
# --------------------------------------------------

def get_aff(
    dist: np.ndarray,
    s_self: np.ndarray,
    s_prey: np.ndarray,
    val: np.ndarray,
    fps: float,
    lambda_: float = 0.4,
    max_seconds: float = 20.0,
) -> np.ndarray:
    """
    Compute time-to-contact-based affordance.

    Parameters
    ----------
    dist : np.ndarray
        Agent-prey distance vector with shape (T,).
    s_self : np.ndarray
        Agent speed vector with shape (T,).
    s_prey : np.ndarray
        Prey speed vector with shape (T,).
    val : np.ndarray
        Prey value vector with shape (T,).
    fps : float
        Sampling rate in frames per second.
    lambda_ : float, optional
        Exponential decay constant. Defaults to 0.4.
    max_seconds : float, optional
        Maximum TTC in seconds. Defaults to 20.0.

    Returns
    -------
    np.ndarray
        Affordance vector with shape (T,).
    """
    dist = np.asarray(dist, dtype=float)
    s_self = np.asarray(s_self, dtype=float)
    s_prey = np.asarray(s_prey, dtype=float)
    val = np.asarray(val, dtype=float)

    max_time_frames = max_seconds * fps
    v_close = s_self - s_prey

    ttc_frames = np.full(dist.shape, max_time_frames, dtype=float)

    valid_mask = v_close > 1e-4
    if np.any(valid_mask):
        ttc_frames[valid_mask] = dist[valid_mask] / v_close[valid_mask]

    ttc_frames = np.minimum(ttc_frames, max_time_frames)
    ttc_sec = ttc_frames / fps

    return val * np.exp(-lambda_ * ttc_sec)


def calculate_affordance(
    data: np.ndarray,
    episode_idx: int,
    fps: float = 60.0,
    eps: float = 0.05,
) -> np.ndarray:
    """
    Compute prey affordance records for one monkey episode.

    Parameters
    ----------
    data : np.ndarray
        Episode trajectory array.
    episode_idx : int
        Episode index.
    fps : float, optional
        Sampling rate in frames per second. Defaults to 60.0.
    eps : float, optional
        Minimum value offset for affordance scaling. Defaults to 0.05.

    Returns
    -------
    np.ndarray
        Episode-level affordance array with columns:
        episode, prey1_value, prey2_value, prey1_distance, prey2_distance,
        prey1_affordance, prey2_affordance
    """
    data = np.asarray(data, dtype=float)

    agent_pos_raw = data[:, :2]
    prey1_pos_raw = data[:, 2:4]
    prey2_pos_raw = data[:, 4:6]

    prey1_value = data[:, 9]
    prey2_value = data[:, 10]
    
    prey1_value_adj = eps + (1.0 - eps) * prey1_value
    prey2_value_adj = eps + (1.0 - eps) * prey2_value

    prey1_distance = euclidean_distance(prey1_pos_raw, agent_pos_raw)
    prey2_distance = euclidean_distance(prey2_pos_raw, agent_pos_raw)

    vel_agent, _ = get_vel_acc(agent_pos_raw)
    vel_prey1, _ = get_vel_acc(prey1_pos_raw)
    vel_prey2, _ = get_vel_acc(prey2_pos_raw)

    spd_agent = np.linalg.norm(vel_agent, axis=1)
    spd_prey1 = np.linalg.norm(vel_prey1, axis=1)
    spd_prey2 = np.linalg.norm(vel_prey2, axis=1)

    prey1_affordance = get_aff(
        dist=prey1_distance,
        s_self=spd_agent,
        s_prey=spd_prey1,
        val=prey1_value_adj,
        fps=fps,
    )
    prey2_affordance = get_aff(
        dist=prey2_distance,
        s_self=spd_agent,
        s_prey=spd_prey2,
        val=prey2_value_adj,
        fps=fps,
    )

    epi_num = np.full((data.shape[0], 1), episode_idx, dtype=float)

    return np.hstack(
        (
            epi_num,
            prey1_value[:, None],
            prey2_value[:, None],
            prey1_distance[:, None],
            prey2_distance[:, None],
            prey1_affordance[:, None],
            prey2_affordance[:, None],
        )
    )


# --------------------------------------------------
# Episode collection
# --------------------------------------------------

def collect_affordance_df(data: np.ndarray) -> pd.DataFrame:
    """
    Convert a set of monkey episodes into an affordance dataframe.

    Parameters
    ----------
    data : np.ndarray
        Collection of monkey episode trajectories.

    Returns
    -------
    pd.DataFrame
        Episode-level affordance dataframe.
    """
    column_names = [
        "episode",
        "prey1_value",
        "prey2_value",
        "prey1_distance",
        "prey2_distance",
        "prey1_affordance",
        "prey2_affordance",
    ]

    records = []
    for episode_idx, episode in enumerate(data, start=1):
        episode_np = calculate_affordance(episode, episode_idx)
        records.append(episode_np)

    records = np.vstack(records)
    return pd.DataFrame(records, columns=column_names)


# --------------------------------------------------
# Long-format restructuring
# --------------------------------------------------

def make_prey_long_df(
    df: pd.DataFrame,
    scale_columns: Optional[Iterable[str]] = ("delta_value", "delta_dist"),
) -> pd.DataFrame:
    """
    Convert prey1/prey2 columns into a prey-level long-format dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Wide dataframe containing prey1/prey2 columns.
    scale_columns : iterable of str, optional
        Columns to rescale to [-1, 1]. Defaults to ("delta_value", "delta_dist").

    Returns
    -------
    pd.DataFrame
        Long-format dataframe with prey-wise records.
    """
    prey1_df = df.loc[:, ["prey1_value", "prey1_distance", "prey1_affordance"]].copy()
    prey2_df = df.loc[:, ["prey2_value", "prey2_distance", "prey2_affordance"]].copy()

    prey1_df.columns = ["value", "distance", "affordance"]
    prey2_df.columns = ["value", "distance", "affordance"]

    prey1_df["p_type"] = "p1"
    prey2_df["p_type"] = "p2"

    prey1_df["delta_dist"] = prey1_df["distance"] - prey2_df["distance"]
    prey2_df["delta_dist"] = prey2_df["distance"] - prey1_df["distance"]

    total_dist = prey1_df["distance"] + prey2_df["distance"]
    prey1_df["total_dist"] = total_dist
    prey2_df["total_dist"] = total_dist

    prey1_df["delta_value"] = prey1_df["value"] - prey2_df["value"]
    prey2_df["delta_value"] = prey2_df["value"] - prey1_df["value"]

    total_df = pd.concat([prey1_df, prey2_df], axis=0, ignore_index=True)

    if scale_columns is not None:
        for col in scale_columns:
            total_df[f"scaled_{col}"] = scale_to_minus1_1(total_df[col])

    return total_df


# --------------------------------------------------
# Combined monkey preprocessing
# --------------------------------------------------

def preprocess_monkey_combined(
    dfs: list[pd.DataFrame],
    dist_filter_min: float = -0.9,
    dist_filter_max: float = 0.9,
    n_dist_bins: int = 20,
) -> pd.DataFrame:
    """
    Preprocess multiple monkey affordance dataframes with shared scaling.

    Parameters
    ----------
    dfs : list[pd.DataFrame]
        List of wide-format monkey affordance dataframes.
    dist_filter_min : float, optional
        Lower bound for scaled delta distance filtering. Defaults to -0.9.
    dist_filter_max : float, optional
        Upper bound for scaled delta distance filtering. Defaults to 0.9.
    n_dist_bins : int, optional
        Number of bins for scaled delta distance. Defaults to 20.

    Returns
    -------
    pd.DataFrame
        Combined processed dataframe for affordance analysis.
    """
    long_dfs = [make_prey_long_df(df, scale_columns=None) for df in dfs]
    total_all = pd.concat(long_dfs, ignore_index=True)

    total_all["scaled_delta_value"] = scale_to_minus1_1(total_all["delta_value"])
    total_all["scaled_delta_dist"] = scale_to_minus1_1(total_all["delta_dist"])

    total_all = total_all[
        (total_all["scaled_delta_dist"] > dist_filter_min) &
        (total_all["scaled_delta_dist"] < dist_filter_max)
    ].copy()

    total_all["delta_dist_bin"] = pd.cut(
        total_all["scaled_delta_dist"],
        bins=n_dist_bins,
    )
    total_all['delta_dist_bin'] = total_all['delta_dist_bin'].astype(str) 
    selected_columns = [
        "scaled_delta_dist",
        "delta_dist_bin",
        "scaled_delta_value",
        "affordance",
    ]

    return total_all[selected_columns]

# --------------------------------------------------
# Pipeline runner
# --------------------------------------------------

def run_monkey_affordance_pipeline(
    monkey_data_dir: str | Path,
    output_dir: str | Path,
) -> pd.DataFrame:
    """
    Run the full monkey affordance preprocessing pipeline.

    Parameters
    ----------
    monkey_data_dir : str or Path
        Directory containing monkey .mat files.
    output_dir : str or Path
        Output directory.

    Returns
    -------
    pd.DataFrame
        Final processed monkey dataframe.
    """
    h_data, k_data = load_monkey_pair(monkey_data_dir)

    _, prey11_h, _ = classify_monkey_episodes_by_task(h_data)
    _, prey11_k, _ = classify_monkey_episodes_by_task(k_data)

    final_h_df = collect_affordance_df(prey11_h)
    final_k_df = collect_affordance_df(prey11_k)

    processed_df = preprocess_monkey_combined(dfs=[final_h_df, final_k_df])

    save_monkey_affordance_outputs(
        raw_dfs={
            "H": final_h_df,
            "K": final_k_df,
        },
        processed_df=processed_df,
        output_dir=output_dir,
        prefix="monkey_affordance",
    )

    return processed_df