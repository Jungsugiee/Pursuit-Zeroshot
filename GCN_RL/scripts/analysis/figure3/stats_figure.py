from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import statsmodels.api as sm
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
from scripts.analysis.utils.stats_utils import (save_figure_stats,
                                                perform_unpaired_tests,
                                                report_model_regression_result)


# --------------------------------------------------
# Panel-specific statistics
# --------------------------------------------------

def run_panel_c1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="medium"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="prey_num",  
        equal_var=False,    
        experiment_tag="fig3_d_medium"
    )

    return result_df

def run_panel_c2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel c statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="high"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="prey_num",  
        equal_var=False,    
        experiment_tag="high"
    )

    return result_df
# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure3_stats(
    data_root: str | Path,
) -> pd.DataFrame:
    """
    Build a combined statistics dataframe for figure 3.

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
        figure_name="figure3",
    )

    stats_dict = {}

    if "figure3_c" in panel_data:
        stats_dict["figure3_c1"] = run_panel_c1_stats(panel_data["figure3_c"].copy())
    if "figure3_c" in panel_data:
        stats_dict["figure3_c2"] = run_panel_c2_stats(panel_data["figure3_c"].copy())
    if not stats_dict:
        raise ValueError("No panel data found for figure 3 statistics.")

    return stats_dict


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure3_stat_pipeline(
    data_root: str | Path,
    save_path: str | Path,
) -> pd.DataFrame:
    """
    Run figure 2 statistics and save results as a single CSV file.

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
    stats_df = build_figure3_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_figure3_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )
