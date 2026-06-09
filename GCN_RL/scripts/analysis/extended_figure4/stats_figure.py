from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import statsmodels.api as sm
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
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


def run_panel_a1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel a statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="size_type",  
        equal_var=False,    
        experiment_tag="ex_fig4_a1"
    )
    return result_df

def run_panel_a2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel a statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag="ex_fig4_a1"
    )
    return result_df

def run_panel_b1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel b statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="speed_type",  
        equal_var=False,    
        experiment_tag="ex_fig4_b1"
    )
    return result_df

def run_panel_b2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel b statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag="ex_fig4_b2"
    )
    return result_df

def run_panel_c1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel c statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="friction_type",  
        equal_var=False,    
        experiment_tag="ex_fig4_c1"
    )
    return result_df

def run_panel_c2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel c statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag="ex_fig4_c2"
    )
    return result_df

def run_panel_d1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="prey_num",  
        equal_var=False,    
        experiment_tag="ex_fig4_d1"
    )
    return result_df

def run_panel_d2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag="ex_fig4_d2"
    )
    return result_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_ex_figure4_stats(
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
        figure_name="extended_figure4",
    )

    stats_dict = {}

    if "ex_figure4_a1" in panel_data:
        stats_dict["ex_figure4_a1"] = run_panel_a1_stats(panel_data["ex_figure4_a1"].copy())
    if "ex_figure4_a2" in panel_data:
        stats_dict["ex_figure4_a2"] = run_panel_a2_stats(panel_data["ex_figure4_a2"].copy())
    if "ex_figure4_b1" in panel_data:
        stats_dict["ex_figure4_b1"] = run_panel_b1_stats(panel_data["ex_figure4_b1"].copy())
    if "ex_figure4_b2" in panel_data:
        stats_dict["ex_figure4_b2"] = run_panel_b2_stats(panel_data["ex_figure4_b2"].copy())
    if "ex_figure4_c1" in panel_data:
        stats_dict["ex_figure4_c1"] = run_panel_c1_stats(panel_data["ex_figure4_c1"].copy())
    if "ex_figure4_c2" in panel_data:
        stats_dict["ex_figure4_c2"] = run_panel_c2_stats(panel_data["ex_figure4_c2"].copy())
    if "ex_figure4_d1" in panel_data:
        stats_dict["ex_figure4_d1"] = run_panel_d1_stats(panel_data["ex_figure4_d1"].copy())
    if "ex_figure4_d2" in panel_data:
        stats_dict["ex_figure4_d2"] = run_panel_d2_stats(panel_data["ex_figure4_d2"].copy())
    if not stats_dict:
        raise ValueError("No panel data found for extended figure 4 statistics.")


    return stats_dict


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_ex_figure4_stat_pipeline(
    data_root: str | Path,
    save_path: str | Path,
) -> pd.DataFrame:
    """
    Run extended figure 4 statistics and save results as a single CSV file.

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
    stats_df = build_ex_figure4_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_ex_figure4_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )
