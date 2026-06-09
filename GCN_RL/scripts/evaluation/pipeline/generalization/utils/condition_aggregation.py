"""
Condition-level aggregation utilities for generalization analysis.

This module reorganizes a merged multi-model summary dataframe into
condition-centered data structures used for figure preparation.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def condition_processor(
    condition_group: str,
    df: pd.DataFrame,
    base_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Apply condition-specific preprocessing shared across figures.

    This function standardizes condition-dependent labels and, when needed,
    appends a baseline dataframe for comparison.

    Parameters
    ----------
    condition_group : str
        Higher-level condition category (e.g., "size", "speed", "friction").
    df : pd.DataFrame
        Data for the selected condition group.
    base_df : pd.DataFrame, optional
        Baseline dataframe used for conditions that require a reference
        comparison (e.g., speed, friction).

    Returns
    -------
    pd.DataFrame
        Condition-specific processed dataframe.
    """
    df = df.copy()
    base_df = None if base_df is None else base_df.copy()

    # common 
    convert_reward_dict = {-0.1: -1.0, 0.0: 12, 0.25: 36, 0.5: 60, 0.75: 84, 1: 108}
    df['real_result'] = df['result_value'].replace(convert_reward_dict)
    df['reward_rate'] = df['real_result'] / df['length']
    base_df['real_result'] = base_df['result_value'].replace(convert_reward_dict)
    base_df['reward_rate'] = base_df['real_result'] / base_df['length']
    
    if "size" in condition_group:
        df["size_type"] = np.where(
            df["condition_name"].str.contains("small"),
            "1280X720",
            np.where(
                df["condition_name"].str.contains("large"),
                "2560X1440",
                "1920X1080",
            ),
        )
        output_df = df

    elif "speed" in condition_group:
        if base_df is None:
            raise ValueError("base_df is required for speed condition processing.")

        base_df["speed_type"] = "10-14"
        df["speed_type"] = np.where(
            df["condition_name"].str.contains("slow"),
            "4-8",
            "7-11",
        )
        output_df = pd.concat([df, base_df], ignore_index=True)

    elif "friction" in condition_group:
        if base_df is None:
            raise ValueError("base_df is required for friction condition processing.")

        base_df["friction"] = 0.0
        base_df["friction_type"] = r"$\mu$"

        df["friction"] = np.where(
            df["condition_name"].str.contains("decrease"),
            -0.1,
            0.1,
        )
        df["friction_type"] = np.where(
            df["friction"] == -0.1,
            r"$\mu$ - 0.1",
            r"$\mu$ + 0.1",
        )
        output_df = pd.concat([df, base_df], ignore_index=True)

    elif "predator" in condition_group:
        df["caught"] = np.where(df["result_value"] < 0, True, False)
        df["catch_pred"] = np.where(df["caught"], False, True)
        output_df = df

    elif "uncatchable" in condition_group:
        df['delta_value'] = df['delta_v'].map({5.00: 1.0, 4.25: 0.25, 4.50: 0.5, 4.75: 0.75})

        output_df = df

    else:
        # Default branch covers prey-number conditions and any uncategorized case.
        output_df = df

    return output_df


def add_condition_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a higher-level condition grouping column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing a 'condition_name' column.

    Returns
    -------
    pd.DataFrame
        Dataframe with a new 'condition_group' column.
    """
    df = df.copy()
    df["condition_group"] = "unknown"

    df.loc[df["condition_name"].str.contains("size"), "condition_group"] = "size"
    df.loc[df["condition_name"].str.contains("friction"), "condition_group"] = "friction"
    df.loc[df["condition_name"].str.contains("speed"), "condition_group"] = "speed"
    df.loc[df["condition_name"].str.contains("prey"), "condition_group"] = "number"
    df.loc[df["condition_name"].str.contains("predator"), "condition_group"] = "predator"
    df.loc[df["condition_name"].str.contains("uncatchable"), "condition_group"] = "uncatchable"

    return df


def concat_models_by_condition(
    merged_df: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Split a merged multi-model dataframe by condition group and apply
    shared condition-level preprocessing.

    Parameters
    ----------
    merged_df : pd.DataFrame
        Concatenated dataframe across selected models.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary mapping condition_group -> processed dataframe.
    """
    df = add_condition_group(merged_df)

    # Baseline condition used for speed and friction comparisons.
    base_df = df[df["condition_name"].str.contains("prey2")].copy()

    output_dict: Dict[str, pd.DataFrame] = {}

    for condition_group, cond_df in df.groupby("condition_group", sort=False):
        processed_df = condition_processor(
            condition_group=condition_group,
            df=cond_df.copy(),
            base_df=base_df,
        )
        output_dict[condition_group] = processed_df

    return output_dict


def select_agent_types_for_figure(
    df: pd.DataFrame,
    agent_types: List[str],
) -> pd.DataFrame:
    """
    Select only the agent types used in a given figure.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    agent_types : list of str
        Agent types to retain.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe.
    """
    return df[df["agent_type"].isin(agent_types)].copy()


def make_figure_generalization_data(
    condition_dict: Dict[str, pd.DataFrame],
    condition_group: str,
    agent_types: List[str],
) -> pd.DataFrame:
    """
    Prepare figure-ready generalization data for one condition group.

    Parameters
    ----------
    condition_dict : Dict[str, pd.DataFrame]
        Dictionary produced by concat_models_by_condition().
    condition_group : str
        Condition group to extract (e.g., "size", "speed").
    agent_types : list of str
        Agent types used in the target figure.

    Returns
    -------
    pd.DataFrame
        Figure-specific filtered dataframe.
    """
    df = condition_dict[condition_group].copy()
    return select_agent_types_for_figure(df, agent_types)