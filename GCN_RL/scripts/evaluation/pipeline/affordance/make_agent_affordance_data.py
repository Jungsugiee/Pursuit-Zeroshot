'''
processed_df = run_agent_affordance_pipeline(
    folder_path="data/generalization/test_runs/base_model",
    output_dir="data/affordance/agent",
    filtered_word="2",
    source_word="model",
)
'''


from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import make_file_dict, save_affordance_outputs
from scripts.evaluation.pipeline.common.math_kinematics import scale_to_minus1_1, get_max_nonzero_indices

# --------------------------------------------------
# Episode-level affordance summary
# --------------------------------------------------

def make_attn_dataframe_from_episode_df(
    ep_df: pd.DataFrame,
    episode: int,
    seed: int,
    parallel: bool = True,
) -> pd.DataFrame:
    """
    Convert one raw episode trajectory into a step-level affordance summary array.

    Parameters
    ----------
    data : pd.DataFrame
        Raw episode trajectory.
    episode : int
        Episode index.
    seed: int
        seed index.
    parallel : bool, optional
        Whether to use the parallel affordance output columns.
        Defaults to True.

    Returns
    -------
    pd.DataFrame
        Step-level summary array for one episode.
    """
    ep_df = ep_df.sort_values("step_idx").iloc[:-1].copy()

    ep_df["episode"] = episode
    ep_df["time_step"] = np.arange(1, len(ep_df) + 1)
    ep_df["seed"] = seed
    ep_df["catch"] = bool(ep_df["done"].iloc[-1])
    ep_df["total_timesteps"] = len(ep_df)

    agent_xy = ep_df[["agent_x", "agent_y"]].to_numpy()

    prey_attn_cols = [f"prey{i}_attn" for i in range(1, 6)]
    prey_out_cols = [f"prey{i}_s_attn" for i in range(1, 6)] if parallel else prey_attn_cols

    prey_dists = []
    for i in range(1, 6):
        prey_xy = ep_df[[f"prey{i}_x", f"prey{i}_y"]].to_numpy()
        dist = np.linalg.norm(agent_xy - prey_xy, axis=1)
        ep_df[f"p{i}_dist"] = dist
        prey_dists.append(dist)

    attn_matrix = ep_df[prey_out_cols].to_numpy()
    ep_df["targets"] = ep_df["target"] - 1
    ep_df["real_targets"] = get_max_nonzero_indices(attn_matrix)

    ep_df["change_of_mind"] = np.insert(np.diff(ep_df["targets"]), 0, 0)

    initial_values = np.array([ep_df[f"prey{i}_value"].iloc[0] for i in range(1, 6)])
    int_targets = ep_df["targets"].astype(int).to_numpy() - 1
    ep_df["target_values"] = initial_values[int_targets]
    ep_df["delta_target_values"] = np.insert(np.diff(ep_df["target_values"]), 0, 0)

    sorted_values = sorted(set(initial_values), reverse=True)
    ep_df["max_values"] = (sorted_values[0] - 10) / 4.0
    second_val = sorted_values[1] if len(sorted_values) > 1 else sorted_values[0]
    ep_df["second_largest_values"] = (second_val - 10) / 4.0
    ep_df["delta_value"] = ep_df["max_values"] - ep_df["second_largest_values"]

    for i in range(1, 6):
        ep_df[f"p{i}_idx"] = ep_df[f"prey{i}_idx"]
        ep_df[f"p{i}_x"] = ep_df[f"prey{i}_x"]
        ep_df[f"p{i}_y"] = ep_df[f"prey{i}_y"]
        ep_df[f"p{i}_value"] = ep_df[f"prey{i}_value"]
        ep_df[f"p{i}_attn"] = ep_df[f"prey{i}_attn"]
        ep_df[f"p{i}_out"] = ep_df[f"prey{i}_s_attn"] if parallel else ep_df[f"prey{i}_attn"]

    min_last_dist = min(dist[-1] for dist in prey_dists)
    for i, dist in enumerate(prey_dists, start=1):
        ep_df[f"p{i}_catch"] = int((dist[-1] == min_last_dist) and (min_last_dist < 127))
        ep_df[f"p{i}_target"] = (ep_df["real_targets"] == (i - 1)).astype(int)

    keep_cols = [
        "catch", "total_timesteps", "seed", "episode", "time_step",
        "targets", "real_targets", "target_values", "change_of_mind",
        "delta_target_values", "max_values", "second_largest_values", "delta_value",
        "p1_idx", "p2_idx", "p3_idx", "p4_idx", "p5_idx",
        "agent_x", "agent_y",
        "p1_x", "p1_y", "p2_x", "p2_y", "p3_x", "p3_y", "p4_x", "p4_y", "p5_x", "p5_y",
        "p1_value", "p2_value", "p3_value", "p4_value", "p5_value",
        "p1_dist", "p2_dist", "p3_dist", "p4_dist", "p5_dist",
        "p1_attn", "p2_attn", "p3_attn", "p4_attn", "p5_attn",
        "p1_out", "p2_out", "p3_out", "p4_out", "p5_out",
        "p1_catch", "p2_catch", "p3_catch", "p4_catch", "p5_catch",
        "p1_target", "p2_target", "p3_target", "p4_target", "p5_target",
    ]
    return ep_df[keep_cols].copy()


# --------------------------------------------------
# Long-format restructuring
# --------------------------------------------------

def preprocessing_df(data: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Restructure affordance summary data into a long-format prey-level dataframe.

    This function keeps prey1 and prey2 as separate rows and computes
    relative distance/value differences between the two prey.

    Parameters
    ----------
    data : pd.DataFrame
        Step-level affordance summary dataframe.
    source : str
        Source label.

    Returns
    -------
    pd.DataFrame
        Prey-level long-format dataframe.
    """
    data = data.copy()
    data["source"] = source

    prey1_df = data[
        [
            "catch",
            "source",
            "seed",
            "time_step",
            "p1_idx",
            "p1_value",
            "p1_attn",
            "p1_out",
            "p1_dist",
            "p1_catch",
            "delta_value",
            "targets",
            "p1_target",
        ]
    ].copy()

    prey2_df = data[
        [
            "catch",
            "source",
            "seed",
            "time_step",
            "p2_idx",
            "p2_value",
            "p2_attn",
            "p2_out",
            "p2_dist",
            "p2_catch",
            "delta_value",
            "targets",
            "p2_target",
        ]
    ].copy()

    col_names = [
        "catch",
        "source",
        "seed",
        "time_step",
        "idx",
        "value",
        "affordance",
        "output",
        "dist",
        "catch_prey",
        "delta_value",
        "target",
        "target_prey",
    ]

    prey1_df.columns = col_names
    prey2_df.columns = col_names

    prey1_df["p_type"] = "p1"
    prey2_df["p_type"] = "p2"

    prey1_df["delta_dist"] = prey1_df["dist"] - prey2_df["dist"]
    prey2_df["delta_dist"] = prey2_df["dist"] - prey1_df["dist"]

    prey1_df["delta_value_2"] = prey1_df["value"] - prey2_df["value"]
    prey2_df["delta_value_2"] = prey2_df["value"] - prey1_df["value"]

    return pd.concat([prey1_df, prey2_df], ignore_index=True)


# --------------------------------------------------
# Rollout dict -> affordance dataframes
# --------------------------------------------------

def build_affordance_dataframe(
    file_dict: Dict[str, pd.DataFrame],
    filtered_word: str,
    source_word: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build raw and refined affordance dataframes from rollout data.

    Parameters
    ----------
    file_dict : dict[str, pd.DataFrame]
        Mapping from rollout file stem to dataframe.
    filtered_word : str
        Keyword used to select target rollout sources.
    source_word : str
        Source label to assign to the final dataframe.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        refined_df, raw_df
    """
    raw_df_list = []
    episode = 0

    for key, step_df in file_dict.items():
        source = key.split("_")[0]

        if filtered_word not in source:
            continue

        step_df = step_df.sort_values(["seed", "trial_idx", "step_idx"]).reset_index(drop=True)

        for (seed_idx, trial_idx), ep_df in step_df.groupby(["seed", "trial_idx"], sort=False):
            if len(ep_df) <= 1:
                continue

            ep_df = ep_df.sort_values("step_idx").reset_index(drop=True)

            episode_raw_df = make_attn_dataframe_from_episode_df(
                ep_df=ep_df,
                episode=episode,
                seed=seed_idx,
                parallel=True,
            )

            raw_df_list.append(episode_raw_df)
            episode += 1

    if not raw_df_list:
        raise ValueError(f"No matching rollout data found for filtered_word='{filtered_word}'")

    raw_df = pd.concat(raw_df_list, ignore_index=True)
    refined_df = preprocessing_df(raw_df, source_word)

    return refined_df, raw_df


# --------------------------------------------------
# Affordance analysis preprocessing
# --------------------------------------------------

def preprocess_agent_data(
    df: pd.DataFrame,
    version_col: str = "seed",
    delta_dist_col: str = "delta_dist",
    delta_value_col: str = "delta_value_2",
    affordance_col: str = "affordance",
    dist_min: float = -0.9,
    dist_max: float = 0.9,
    n_bins: int = 20,
) -> pd.DataFrame:
    """
    Preprocess agent affordance data for downstream analysis.

    Parameters
    ----------
    df : pd.DataFrame
        Refined affordance dataframe.
    version_col : str, optional
        Version column name.
    delta_dist_col : str, optional
        Distance-difference column name.
    delta_value_col : str, optional
        Value-difference column name.
    affordance_col : str, optional
        Affordance column name.
    dist_min : float, optional
        Minimum scaled distance retained.
    dist_max : float, optional
        Maximum scaled distance retained.
    n_bins : int, optional
        Number of bins for scaled distance.

    Returns
    -------
    pd.DataFrame
        Processed dataframe for affordance analysis.
    """
    out = df[[version_col, delta_dist_col, delta_value_col, affordance_col]].copy()

    out["scaled_delta_dist"] = scale_to_minus1_1(out[delta_dist_col])
    out["scaled_delta_value"] = scale_to_minus1_1(out[delta_value_col])

    out = out[
        (out["scaled_delta_dist"] > dist_min) &
        (out["scaled_delta_dist"] < dist_max)
    ].copy()

    out["delta_dist_bin"] = pd.cut(out["scaled_delta_dist"], bins=n_bins)
    out['delta_dist_bin'] = out['delta_dist_bin'].astype(str) 

    return out[
        [
            version_col,
            "scaled_delta_dist",
            "delta_dist_bin",
            "scaled_delta_value",
            affordance_col,
        ]
    ].rename(columns={version_col: "seed", affordance_col: "affordance"})


# --------------------------------------------------
# Pipeline runner
# --------------------------------------------------

def run_agent_affordance_pipeline(
    folder_path: str | Path,
    output_dir: str | Path,
    *,
    filtered_word: str,
    source_word: str,
) -> pd.DataFrame:
    """
    Run the full agent affordance preprocessing pipeline.

    Parameters
    ----------
    folder_path : str or Path
        Directory containing rollout parquet files.
    output_dir : str or Path
        Output directory.
    filtered_word : str
        Keyword used to select rollout sources.
    source_word : str
        Source label used in the processed dataframe.

    Returns
    -------
    pd.DataFrame
        Final processed affordance dataframe.
    """
    file_dict = make_file_dict(folder_path)
    refined_df, raw_df = build_affordance_dataframe(
        file_dict=file_dict,
        filtered_word=filtered_word,
        source_word=source_word,
    )

    processed_df = preprocess_agent_data(refined_df)

    save_affordance_outputs(
        refined_df=refined_df,
        raw_df=raw_df,
        output_dir=output_dir,
        prefix="agent_affordance",
    )

    processed_df.to_parquet(Path(output_dir) / "agent_affordance_processed.parquet", index=False)

    return processed_df