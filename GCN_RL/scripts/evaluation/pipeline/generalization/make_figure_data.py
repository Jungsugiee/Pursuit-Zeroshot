"""
Build figure-ready generalization datasets.

This script converts a merged multi-model summary dataframe into
figure-specific datasets. The main processing steps are:

1. Load the merged summary dataframe
2. Split and preprocess data by condition group
3. Select figure-specific agent types
4. Save figure-ready outputs
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from .utils.condition_aggregation import (
    concat_models_by_condition,
    make_figure_generalization_data,
)



# --------------------------------------------------
# I/O helpers
# --------------------------------------------------

def load_merged_summary(path: str | Path) -> pd.DataFrame:
    """
    Load the merged multi-model summary dataframe.

    Parameters
    ----------
    path : str or Path
        Path to the merged parquet file.

    Returns
    -------
    pd.DataFrame
        Merged summary dataframe.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Merged summary file does not exist: {path}")
    return pd.read_parquet(path)


def save_figure_dataframe(df: pd.DataFrame, output_path: str | Path) -> None:
    """
    Save a figure-ready dataframe as parquet.

    Parameters
    ----------
    df : pd.DataFrame
        Figure-ready dataframe.
    output_path : str or Path
        Output parquet path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)


# --------------------------------------------------
# Build one figure dataset
# --------------------------------------------------

def build_one_figure_data(
    merged_df: pd.DataFrame,
    figure_name: str,
    condition_groups: List[str],
    agent_types: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Build figure-ready data for one figure.

    Parameters
    ----------
    merged_df : pd.DataFrame
        Merged multi-model summary dataframe.
    figure_name : str
        Figure identifier.
    condition_groups : list of str
        Condition groups used in the figure.
    agent_types : list of str
        Agent types used in the figure.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary mapping condition_group -> figure-ready dataframe.
    """
    condition_dict = concat_models_by_condition(merged_df)

    output_dict: Dict[str, pd.DataFrame] = {}
    for condition_group in condition_groups:
        if condition_group not in condition_dict:
            print(
                f"[Warning] Condition group '{condition_group}' not found for {figure_name}."
            )
            continue

        figure_df = make_figure_generalization_data(
            condition_dict=condition_dict,
            condition_group=condition_group,
            agent_types=agent_types,
        )
        output_dict[condition_group] = figure_df

    return output_dict


# --------------------------------------------------
# Build all figures
# --------------------------------------------------

def build_all_figure_data(
    merged_summary_path: str | Path,
    output_dir: str | Path,
    figure_configs: Dict[str, Dict[str, List[str]]],
) -> None:
    """
    Build and save all configured figure datasets.

    Parameters
    ----------
    merged_summary_path : str or Path
        Path to merged summary parquet.
    output_dir : str or Path
        Directory for figure-ready outputs.
    figure_configs: dict
        Mapping of figure name to configuration, e. g.
    """
    merged_df = load_merged_summary(merged_summary_path)
    output_dir = Path(output_dir)

    for figure_name, figure_cfg in figure_configs.items():
        agent_types = figure_cfg.get("agents", [])
        condition_groups = figure_cfg.get("conditions", [])

        figure_dict = build_one_figure_data(
            merged_df=merged_df,
            figure_name=figure_name,
            condition_groups=condition_groups,
            agent_types=agent_types,
        )

        for condition_group, df in figure_dict.items():
            out_path = output_dir / figure_name / f"{figure_name}_{condition_group}.parquet"
            save_figure_dataframe(df, out_path)
            print(
                f"Saved {figure_name} / {condition_group}: "
                f"rows={len(df):,}, cols={len(df.columns)}"
            )


# --------------------------------------------------
# Example runner
# --------------------------------------------------

def run_make_figure_data(
    merged_summary_path: str | Path,
    output_dir: str | Path,
    figure_configs: Dict[str, Dict[str, List[str]]],
) -> None:
    """
    Run the full figure-data preparation pipeline.

    Parameters
    ----------
    merged_summary_path : str or Path
        Path to merged summary parquet.
    output_dir : str or Path
        Output directory for figure-ready parquet files.
    figurec_config: Dict
        nested dictionary 
    """
    build_all_figure_data(
        merged_summary_path=merged_summary_path,
        output_dir=output_dir,
        figure_configs=figure_configs,
    )