from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import yaml
import pandas as pd
import argparse

# --------------------------------------------------
# Basic parquet I/O
# --------------------------------------------------

def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
    
def load_parquet_df(path: str | Path) -> pd.DataFrame:
    """
    Load a parquet dataframe from disk.

    Parameters
    ----------
    path : str or Path
        Path to a parquet file.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(path)


def save_parquet_df(df: pd.DataFrame, path: str | Path) -> None:
    """
    Save a dataframe to parquet.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe to save.
    path : str or Path
        Output parquet path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)

def make_file_dict(folder_path: str | Path) -> Dict[str, pd.DataFrame]:
    """
    Load all step-level rollout parquet files from a directory.

    Parameters
    ----------
    folder_path : str or Path
        Directory containing rollout parquet files.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping from filename stem to step-level dataframe.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")

    file_dict: Dict[str, pd.DataFrame] = {}
    for file_path in sorted(folder.glob("*.parquet")):
        file_dict[file_path.stem] = pd.read_parquet(file_path)

    if not file_dict:
        raise FileNotFoundError(f"No rollout parquet files found in: {folder_path}")

    return file_dict

# --------------------------------------------------
# Shared data loader
# --------------------------------------------------

def load_shared_data(
    data_root: str | Path,
    file_map: Dict[str, str],
) -> Dict[str, pd.DataFrame]:
    """
    Load shared preprocessed data files used across multiple figures.

    This function is intended for data sources that are referenced globally,
    such as prediction metrics shared across several figures.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing the data hierarchy.
    file_map : dict[str, str]
        Mapping from alias name to relative file path.

        Example
        -------
        {
            "prediction": "generalization/prediction/raw/prediction_metrics/all_prediction.parquet",
            "attention": "generalization/attention/all_attention.parquet",
        }

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary mapping alias names to loaded dataframes.
    """
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    shared_data: Dict[str, pd.DataFrame] = {}

    for alias, rel_path in file_map.items():
        file_path = data_root / rel_path
        if not file_path.exists():
            raise FileNotFoundError(f"Shared data file not found: {file_path}")

        shared_data[alias] = pd.read_parquet(file_path)

    return shared_data


# --------------------------------------------------
# Figure-specific condition data loader
# --------------------------------------------------

def load_figure_condition_data(
    data_root: str | Path,
    figure_name: str,
) -> Dict[str, pd.DataFrame]:
    """
    Load all condition-level parquet files for one figure.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing figure-level subdirectories.
        For example:
            data/generalization/figure_data
    figure_name : str
        Figure directory name, such as 'figure2' or 'figure3'.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary mapping condition names (file stems) to dataframes.
    """
    figure_dir = Path(data_root) / figure_name
    if not figure_dir.exists():
        raise FileNotFoundError(f"Figure data directory not found: {figure_dir}")

    figure_data: Dict[str, pd.DataFrame] = {}

    for file_path in sorted(figure_dir.glob("*.parquet")):
        figure_data[file_path.stem] = pd.read_parquet(file_path)

    if not figure_data:
        raise FileNotFoundError(f"No parquet files found in: {figure_dir}")

    return figure_data


# --------------------------------------------------
# 4. Panel-ready data loader
# --------------------------------------------------

def load_panel_data(path: str | Path) -> pd.DataFrame:
    """
    Load one panel-ready dataframe saved as parquet.

    Parameters
    ----------
    path : str or Path
        Path to one panel parquet file.

    Returns
    -------
    pd.DataFrame
        Loaded panel dataframe.
    """
    return load_parquet_df(path)


def load_figure_panel_data(
    data_root: str | Path,
    figure_name: str,
) -> Dict[str, pd.DataFrame]:
    """
    Load all panel-ready parquet files for one figure.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing saved panel-ready figure data.
    figure_name : str
        Figure directory name.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary mapping panel names to loaded dataframes.
    """
    figure_dir = Path(data_root) / figure_name
    if not figure_dir.exists():
        raise FileNotFoundError(f"Figure panel directory not found: {figure_dir}")

    panel_data: Dict[str, pd.DataFrame] = {}

    for file_path in sorted(figure_dir.glob("*.parquet")):
        panel_data[file_path.stem] = pd.read_parquet(file_path)

    if not panel_data:
        raise FileNotFoundError(f"No panel parquet files found in: {figure_dir}")

    return panel_data


# --------------------------------------------------
# Save helpers
# --------------------------------------------------

def save_panel_data(df: pd.DataFrame, path: str | Path) -> None:
    """
    Save one panel-ready dataframe as parquet.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe to save.
    path : str or Path
        Output parquet path.
    """
    save_parquet_df(df, path)


def save_panel_data_dict(
    panel_data_dict: Dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> None:
    """
    Save a dictionary of panel-ready dataframes as parquet files.

    Parameters
    ----------
    panel_data_dict : dict[str, pd.DataFrame]
        Dictionary mapping panel names to dataframes.
    output_dir : str or Path
        Output directory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for panel_name, df in panel_data_dict.items():
        save_parquet_df(df, output_dir / f"{panel_name}.parquet")


def save_affordance_outputs(
    refined_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    output_dir: str | Path,
    prefix: str = "agent_attention",
) -> None:
    """
    Save processed attention outputs.

    Parameters
    ----------
    refined_df : pd.DataFrame
        Refined long-format dataframe used for downstream analysis.
    raw_df : pd.DataFrame
        Raw step-level attention summary dataframe.
    output_dir : str or Path
        Output directory.
    prefix : str, optional
        File prefix. Defaults to "agent_attention".
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    refined_df.to_parquet(output_dir / f"{prefix}_refined.parquet", index=False)
    raw_df.to_parquet(output_dir / f"{prefix}_raw.parquet", index=False)


def save_monkey_affordance_outputs(
    raw_dfs: dict[str, pd.DataFrame],
    processed_df: pd.DataFrame,
    output_dir: str | Path,
    prefix: str = "monkey_attention",
) -> None:
    """
    Save monkey affordance preprocessing outputs.

    Parameters
    ----------
    raw_dfs : dict[str, pd.DataFrame]
        Raw per-source affordance dataframes.
    processed_df : pd.DataFrame
        Final processed dataframe.
    output_dir : str or Path
        Output directory.
    prefix : str, optional
        File prefix. Defaults to "monkey_attention".
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, df in raw_dfs.items():
        df.to_parquet(output_dir / f"{prefix}_{name}_raw.parquet", index=False)

    processed_df.to_parquet(output_dir / f"{prefix}_processed.parquet", index=False)

# --------------------------------------------------
# Config Validation
# --------------------------------------------------
def get_required(d: dict[str, Any], key: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required config key: {key}")
    return d[key]

# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=description
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    return parser.parse_args()
