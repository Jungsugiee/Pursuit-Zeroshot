"""
Multi-model rollout summarization and aggregation pipeline.

This module performs two linked steps:

1. Generate episode-level behavioral summaries from step-level rollout data
   for each model folder.
2. Concatenate all model summaries into a unified dataframe for analysis.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .utils.episode_summary import run_classification_pipeline


# --------------------------------------------------
#  Standardization helper
# --------------------------------------------------

def standardize_model_df(df: pd.DataFrame, agent_type: str) -> pd.DataFrame:
    """
    Add model label and enforce consistent column ordering.

    Parameters
    ----------
    df : pd.DataFrame
        Episode-level summary dataframe
    agent_type : str
        Model identifier

    Returns
    -------
    pd.DataFrame
        Standardized dataframe with agent_type column
    """
    df = df.copy()
    df["agent_type"] = agent_type

    common_first_cols = [
        "agent_type",
        "source",
        "condition_name",
        "seed",
        "trial_idx",
        "length",
        "catch",
        "catch_better",
        "result_value",
        "catch_value_ranking",
        "greatest_value",
        "max_value",
        "sub_value",
        "delta_v",
        "result_rate",
        "result_value_total",
        "delta_expect_value",
        "com",
        "first_time_com",
        "change_step_intervals",
        "prey_num",
        "values",
        "initial_positions",
    ]

    existing_common = [c for c in common_first_cols if c in df.columns]
    remaining_cols = [c for c in df.columns if c not in existing_common]

    return df[existing_common + remaining_cols]


# --------------------------------------------------
#  Process one model
# --------------------------------------------------

def process_one_model(input_folder: str, agent_type: str) -> pd.DataFrame:
    """
    Generate episode summary dataframe for a single model.

    This function runs the classification pipeline on the model's rollout data
    and attaches a model identifier.

    Parameters
    ----------
    input_folder : str
        Path to model rollout folder
    agent_type : str
        Model identifier

    Returns
    -------
    pd.DataFrame
        Episode-level summary dataframe for the model
    """
    df = run_classification_pipeline(input_folder=input_folder)

    if df.empty:
        print(f"[Warning] Empty dataframe for {agent_type}: {input_folder}")
        return df

    df = standardize_model_df(df, agent_type=agent_type)

    print(f"Loaded {agent_type}: rows={len(df):,}, cols={len(df.columns)}")
    return df


# --------------------------------------------------
#  Aggregate all models
# --------------------------------------------------

def build_merged_model_dataframe(
    model_folder_map: Dict[str, str],
    base_dir: Optional[str],
) -> pd.DataFrame:
    """
    Build a merged dataframe across all models.

    Parameters
    ----------
    model_folder_map : dict
        Mapping from agent_type → folder path
    base_dir : str
        Root directory for relative paths

    Returns
    -------
    pd.DataFrame
        Combined dataframe containing all model summaries
    """
    all_dfs = []

    for agent_type, folder in model_folder_map.items():
        input_folder = str(Path(base_dir) / folder)
        df = process_one_model(input_folder=input_folder, agent_type=agent_type)

        if not df.empty:
            all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()

    merged_df = pd.concat(all_dfs, ignore_index=True, sort=False)

    print(
        f"Concatenated all models: rows={len(merged_df):,}, "
        f"cols={len(merged_df.columns)}"
    )

    return merged_df


# --------------------------------------------------
#  Save helper
# --------------------------------------------------

def save_merged_outputs(df: pd.DataFrame, output_prefix: str) -> None:
    """
    Save merged dataframe to disk.

    Output format:
    - parquet (recommended for analysis)
    """
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(f"{output_prefix}.parquet", index=False)

    print(f"Saved merged outputs to: {output_prefix}")


# --------------------------------------------------
#  Pipeline entry point
# --------------------------------------------------

def run_model_aggregation_pipeline(
    base_dir: str,
    output_prefix: str,
    model_folder_map: Dict[str, str],
) -> pd.DataFrame:
    """
    End-to-end pipeline:
        model rollout folders → episode summaries → merged dataframe

    Parameters
    ----------
    base_dir : str
        Root directory for model folders
    output_prefix : str
        If provided, save outputs to disk
    model_folder_map: Mappping from model label to relative folder path
    Returns
    -------
    pd.DataFrame
        Merged multi-model summary dataframe
    """
    merged_df = build_merged_model_dataframe(
        model_folder_map=model_folder_map,
        base_dir=base_dir,
    )

    if output_prefix and not merged_df.empty:
        save_merged_outputs(merged_df, output_prefix)

    return merged_df