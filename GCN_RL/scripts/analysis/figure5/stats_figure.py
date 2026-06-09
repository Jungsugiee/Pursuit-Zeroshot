from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import statsmodels.api as sm
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data, load_shared_data
from scripts.analysis.utils.seed_aggregation import (aggregate_data_by_seed, 
                                                     build_seed_matrices, 
                                                     make_affordance_matrix)
from scripts.analysis.utils.stats_utils import (save_figure_stats,
                                                perform_unpaired_tests,
                                                report_model_regression_result,
                                                report_cosine_similarity_stats)


# --------------------------------------------------
# Panel-specific statistics
# --------------------------------------------------

def run_panel_c_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    df = df[df['agent_type'] == "Base-model"].copy()
    result_df = report_model_regression_result(
        df=df,
        formula="com ~ prey_num",
        model_type = 'OLS',
        target_term="prey_num", 
        experiment_tag="fig5_c",
    )
    return result_df

def run_panel_d_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    df = df[df['agent_type'] == "Base-model"].copy()
    result_df = report_model_regression_result(
        df=df,
        formula="com ~ delta_v",
        model_type = 'OLS',
        target_term="delta_v", 
        experiment_tag="fig5_d",
    )
    return result_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure5_stats(
    data_root: str | Path,
) -> pd.DataFrame:
    """
    Build a combined statistics dataframe for figure 5.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing figure panel data.

    Returns
    -------
    pd.DataFrame
        Combined figure-level statistics dataframe.
    """

    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="figure5",
    )

    stats_dict = {}

    if "figure5_c" in panel_data:
        stats_dict["figure5_c"] = run_panel_c_stats(panel_data["figure5_c"].copy())
    if "figure5_d" in panel_data:
        stats_dict["figure5_d"] = run_panel_d_stats(panel_data["figure5_d"].copy())
    if not stats_dict:
        raise ValueError("No panel data found for figure 5 statistics.")

    return stats_dict


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure5_stat_pipeline(
    data_root: str | Path,
    save_path: str | Path,
) -> pd.DataFrame:
    """
    Run figure 5 statistics and save results as a single CSV file.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing figure panel data.
    save_path : str or Path
        Output CSV path.

    Returns
    -------
    pd.DataFrame
        Combined figure-level statistics dataframe.
    """
    stats_df = build_figure5_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_figure5_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )
