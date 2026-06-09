from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import statsmodels.api as sm
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
from scripts.analysis.utils.stats_utils import (save_figure_stats,
                                                perform_unpaired_tests)


# --------------------------------------------------
# Panel-specific statistics
# --------------------------------------------------


def run_panel_a_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel a statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch",       
        group_col="size_type",  
        equal_var=False,    
        experiment_tag="supp_fig3_a"
    )
    return result_df


def run_panel_b_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel b statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch",       
        group_col="speed_type",  
        equal_var=False,    
        experiment_tag="supp_fig3_b"
    )
    return result_df



def run_panel_c_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel c statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch",       
        group_col="friction_type",  
        equal_var=False,    
        experiment_tag="supp_fig3_c"
    )
    return result_df

def run_panel_c2_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel c statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag="ex_fig4_d2"
    )
    return result_df

def run_panel_d_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch",       
        group_col="prey_num",  
        equal_var=False,    
        experiment_tag="supp_fig3_d"
    )
    return result_df


# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_supplementary_figure2_stats(
    data_root: str | Path,
) -> pd.DataFrame:
    """
    Build a combined statistics dataframe.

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
        figure_name="supplementary_figure2",
    )

    stats_dict = {}

    if "supp_figure2_a" in panel_data:
        stats_dict["supp_figure2_a1"] = run_panel_a_stats(panel_data["supp_figure2_a"].copy(), "medium")
        stats_dict["supp_figure2_a2"] = run_panel_a_stats(panel_data["supp_figure2_a"].copy(), "high")
    if "supp_figure2_b" in panel_data:
        stats_dict["supp_figure2_b1"] = run_panel_b_stats(panel_data["supp_figure2_b"].copy(), "medium")
        stats_dict["supp_figure2_b2"] = run_panel_b_stats(panel_data["supp_figure2_b"].copy(), "high")
    if "supp_figure2_c" in panel_data:
        stats_dict["supp_figure2_c1"] = run_panel_c_stats(panel_data["supp_figure2_c"].copy(), "medium")
        stats_dict["supp_figure2_c2"] = run_panel_c_stats(panel_data["supp_figure2_c"].copy(), "high")
    if "supp_figure2_d" in panel_data:
        stats_dict["supp_figure2_d1"] = run_panel_d_stats(panel_data["supp_figure2_d"].copy(), "medium")
        stats_dict["supp_figure2_d2"] = run_panel_d_stats(panel_data["supp_figure2_d"].copy(), "high")
    if not stats_dict:
        raise ValueError("No panel data found for supplementary figure 1 statistics.")

    return stats_dict


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_supplementary_figure2_stat_pipeline(
    data_root: str | Path,
    save_path: str | Path,
) -> pd.DataFrame:
    """
    Run supplementary figure 2 statistics and save results as a single CSV file.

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
    stats_df = build_supplementary_figure2_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_supplementary_figure2_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )
