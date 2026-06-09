"""
Episode-level rollout summarization utilities.

This module converts step-level rollout parquet files into episode-level
behavioral summary dataframes.

Pipeline role
-------------
step-level rollout parquet
    -> reconstruct episode trajectories
    -> convert to legacy ndarray format
    -> compute behavioral metrics
    -> return one summary dataframe
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import re

from scripts.evaluation.pipeline.common.math_kinematics import calculate_dist
from scripts.evaluation.pipeline.common.io_utils import make_file_dict


# --------------------------------------------------
#  Episode-level summary function
# --------------------------------------------------

def summarize_data(data: np.ndarray) -> List[Any]:
    """
    Compute summary metrics for one episode trajectory.

    Parameters
    ----------
    data : np.ndarray
        Episode trajectory in legacy format with shape (T, 33).

    Returns
    -------
    List[Any]
        Episode summary metrics:
        [
            catch_bool,
            result_value,
            catch_value_ranking,
            greatest_value,
            max_value,
            sub_value,
            com,
            first_time_com,
            change_step_intervals,
            values,
            initial_positions,
        ]
    """
    try:
        agent_pos = data[:, :2]

        prey_infos = [
            {
                "pos": data[:, 2:4],
                "value": data[0, 4],
                "idx": data[0, 5],
            },
            {
                "pos": data[:, 6:8],
                "value": data[0, 8],
                "idx": data[0, 9],
            },
            {
                "pos": data[:, 10:12],
                "value": data[0, 12],
                "idx": data[0, 13],
            },
            {
                "pos": data[:, 14:16],
                "value": data[0, 16],
                "idx": data[0, 17],
            },
            {
                "pos": data[:, 18:20],
                "value": data[0, 20],
                "idx": data[0, 21],
            },
        ]

        # Keep only valid (non-padded) prey
        valid_prey_infos = [p for p in prey_infos if p["idx"] > 0]

        if len(valid_prey_infos) == 0:
            return []

        positions = [agent_pos] + [p["pos"] for p in valid_prey_infos]
        initial_positions = [pos[0] for pos in positions]
        values = [p["value"] for p in valid_prey_infos]
        targets = data[:, 22]
    except IndexError as e:
        print(f"Data formatting error in summarize_data: {e}")
        return []

    sorted_values = sorted(list(set(values)), reverse=True)
    greatest_value = sorted_values[0]

    distances = calculate_dist(positions, subject_type="human")
    min_dist_idx = np.argmin(distances)
    min_dist = distances[min_dist_idx]

    if min_dist > 127:
        catch_bool = False
        result_value = sorted_values[0]
        max_value = sorted_values[1] if len(sorted_values) > 1 else sorted_values[0]
        catch_value_ranking = -1
        sub_value = -1.0
    else:
        catch_bool = True
        result_value = values[min_dist_idx]
        catch_value_ranking = sorted_values.index(result_value)

        temp_sorted = sorted_values.copy()
        if result_value in temp_sorted:
            temp_sorted.remove(result_value)
        max_value = temp_sorted[0] if temp_sorted else result_value
        sub_value = result_value - max_value

    change_points = np.diff(targets) != 0
    com = np.sum(change_points)

    if com == 0:
        change_step_intervals = np.nan
        first_time_com = 0
    else:
        change_indices = np.where(change_points)[0] + 1
        intervals = np.diff(change_indices)
        change_step_intervals = np.mean(intervals) if intervals.size > 0 else np.nan
        first_time_com = change_indices[0]

    return [
        catch_bool,
        result_value,
        catch_value_ranking,
        greatest_value,
        max_value,
        sub_value,
        com,
        first_time_com,
        change_step_intervals,
        values,
        initial_positions,
    ]


# --------------------------------------------------
# Step-level dataframe -> legacy ndarray
# --------------------------------------------------

def episode_df_to_legacy_array(ep_df: pd.DataFrame) -> np.ndarray:
    """
    Convert one episode dataframe into the legacy ndarray format expected by
    summarize_data().

    Parameters
    ----------
    ep_df : pd.DataFrame
        Step-level dataframe for one episode.

    Returns
    -------
    np.ndarray
        Array of shape (T, 33).
    """
    cols = [
        "agent_x", "agent_y",
        "prey1_x", "prey1_y", "prey1_value", "prey1_idx",
        "prey2_x", "prey2_y", "prey2_value", "prey2_idx",
        "prey3_x", "prey3_y", "prey3_value", "prey3_idx",
        "prey4_x", "prey4_y", "prey4_value", "prey4_idx",
        "prey5_x", "prey5_y", "prey5_value", "prey5_idx",
        "target",
        "prey1_attn", "prey2_attn", "prey3_attn", "prey4_attn", "prey5_attn",
        "prey1_s_attn", "prey2_s_attn", "prey3_s_attn", "prey4_s_attn", "prey5_s_attn",
    ]
    return ep_df[cols].to_numpy(dtype=float)


# --------------------------------------------------
# Apply summarization to one rollout dataframe
# --------------------------------------------------

def apply_classify_to_rollouts(step_df: pd.DataFrame, source_name: str) -> List[Dict[str, Any]]:
    """
    Apply episode-level summarization to one step-level rollout dataframe.

    Episodes are reconstructed by grouping rows by (seed, trial_idx).

    Parameters
    ----------
    step_df : pd.DataFrame
        Step-level rollout dataframe.
    source_name : str
        Source identifier, typically the filename stem.

    Returns
    -------
    List[Dict[str, Any]]
        Episode-level summary rows.
    """
    results: List[Dict[str, Any]] = []

    if step_df.empty:
        return results

    required_cols = {"seed", "trial_idx", "step_idx"}
    missing = required_cols - set(step_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in rollout dataframe: {missing}")

    step_df = step_df.sort_values(["seed", "trial_idx", "step_idx"]).reset_index(drop=True)

    for (seed, trial_idx), ep_df in step_df.groupby(["seed", "trial_idx"], sort=False):
        ep_df = ep_df.sort_values("step_idx")

        ep_array = episode_df_to_legacy_array(ep_df)

        # Preserve original behavior: exclude the final row
        ep_array = ep_array[:-1, :]
        ep_length = len(ep_array)

        if ep_array.ndim != 2 or ep_length < 1:
            continue

        output = summarize_data(ep_array)
        if not output:
            continue

        first_row = ep_df.iloc[0]
        condition_name = first_row.get("condition_name", source_name)

        match = re.search(r"prey(\d+)", condition_name)
        prey_num = int(match.group(1)) if match else 2      

        row = {
            "source": source_name,
            "condition_name": condition_name,
            "seed": int(seed),
            "trial_idx": int(trial_idx),
            "length": ep_length,
            "catch": output[0],
            "result_value": output[1],
            "catch_value_ranking": output[2],
            "greatest_value": output[3],
            "max_value": output[4],
            "sub_value": output[5],
            "com": output[6],
            "first_time_com": output[7],
            "change_step_intervals": output[8],
            "values": output[9],
            "initial_positions": output[10],
            "prey_num": int(first_row["prey_num"]) if "prey_num" in ep_df.columns else prey_num,
            "catch_better": output[2] == 0,
        }

        # Legacy scaling rules
        for col in ["result_value", "max_value", "greatest_value"]:
            if "slow_speed" in condition_name:
                row[col] = (row[col] - 4) / 4.0
            elif "medium_speed" in source_name:
                row[col] = (row[col] - 7) / 4.0
            else:
                row[col] = (row[col] - 10) / 4.0

        row["delta_v"] = abs(row["result_value"] - row["max_value"])
        row["result_value"] = row["result_value"] if row["catch"] else -0.1

        results.append(row)

    return results


# --------------------------------------------------
# Folder -> summary dataframe
# --------------------------------------------------

def build_classification_dataframe(folder_path: str) -> pd.DataFrame:
    """
    Build one episode-level summary dataframe from all rollout parquet files in
    a directory.

    Parameters
    ----------
    folder_path : str
        Directory containing step-level rollout parquet files.

    Returns
    -------
    pd.DataFrame
        Episode-level summary dataframe.
    """
    file_dict = make_file_dict(folder_path)

    all_results: List[Dict[str, Any]] = []
    for source_name, step_df in file_dict.items():
        all_results.extend(
            apply_classify_to_rollouts(step_df, source_name=source_name)
        )

    if not all_results:
        return pd.DataFrame()

    return pd.DataFrame(all_results)


# --------------------------------------------------
# 6. Public pipeline function
# --------------------------------------------------

def run_classification_pipeline(input_folder: str) -> pd.DataFrame:
    """
    Run the full episode-level summarization pipeline for one folder of rollout
    parquet files.

    Parameters
    ----------
    input_folder : str
        Directory containing step-level rollout parquet files.

    Returns
    -------
    pd.DataFrame
        Episode-level summary dataframe.
    """
    return build_classification_dataframe(input_folder)