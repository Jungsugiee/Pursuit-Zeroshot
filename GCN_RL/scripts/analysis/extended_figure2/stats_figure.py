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


def run_panel_a1_stats(df: pd.DataFrame, target_term: str) -> pd.DataFrame:
    """
    Run panel a statistics.
    """
    result_df = report_model_regression_result(df=df,
                                               formula="RMSE ~ Time_Num * agent",
                                               group_col="Time",
                                               target_term=target_term,
                                               experiment_tag="ex_fig2_a_task1")
    return result_df

def run_panel_a2_stats(df: pd.DataFrame, target_term: str) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = report_model_regression_result(df=df,
                                               formula="RMSE ~ Time_Num * agent",
                                               group_col="Time",
                                               target_term=target_term,
                                               experiment_tag="ex_fig2_a_task2")
    return result_df

def run_panel_b1_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel b statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="size_type",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_b1_{control_model}",
        inculde_total = True
    )
    return result_df

def run_panel_b2_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel b statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_b1_{control_model}"
    )
    return result_df

def run_panel_c1_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel c statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="speed_type",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_c1_{control_model}",
        inculde_total = True
    )
    return result_df

def run_panel_c2_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel c statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_c2_{control_model}"
    )
    return result_df

def run_panel_d1_stats(df: pd.DataFrame, control_model: str) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="friction_type",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_d1_{control_model}",
        inculde_total = True
    )
    return result_df

def run_panel_d2_stats(df: pd.DataFrame, control_model:str) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_better",       
        group_col="delta_v",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_d2_{control_model}"
    )
    return result_df

def run_panel_e1_stats(df: pd.DataFrame, control_model:str) -> pd.DataFrame:
    """
    Run panel e statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_pred",       
        group_col="agent_type",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_e1_{control_model}",
        inculde_total = True
    )
    return result_df

def run_panel_e2_stats(df: pd.DataFrame, control_model:str) -> pd.DataFrame:
    """
    Run panel e statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']==control_model],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch_pred",       
        group_col="greatest_value",  
        equal_var=False,    
        experiment_tag=f"ex_fig2_e2_{control_model}"
    )
    return result_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_ex_figure2_stats(
    data_root: str | Path,
) -> pd.DataFrame:
    """
    Build a combined statistics dataframe for extended figure 2.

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
        figure_name="extended_figure2",
    )

    stats_dict = {}

    if "ex_figure2_a1" in panel_data:
        stats_dict["ex_figure2_a1_m"] = run_panel_a1_stats(panel_data["ex_figure2_a1"].copy(), "Time_Num:agent[T.medium]")
        stats_dict["ex_figure2_a1_h"] = run_panel_a1_stats(panel_data["ex_figure2_a1"].copy(), "Time_Num:agent[T.high]")
    if "ex_figure2_a2" in panel_data:
        stats_dict["ex_figure2_a2_m"] = run_panel_a2_stats(panel_data["ex_figure2_a2"].copy(), "Time_Num:agent[T.medium]")
        stats_dict["ex_figure2_a2_h"] = run_panel_a2_stats(panel_data["ex_figure2_a2"].copy(), "Time_Num:agent[T.high]")
    if "ex_figure2_b1" in panel_data:
        stats_dict["ex_figure2_b1_m"] = run_panel_b1_stats(panel_data["ex_figure2_b1"].copy(), "medium")
        stats_dict["ex_figure2_b1_h"] = run_panel_b1_stats(panel_data["ex_figure2_b1"].copy(), "high")
    if "ex_figure2_b2" in panel_data:
        stats_dict["ex_figure2_b2_m"] = run_panel_b2_stats(panel_data["ex_figure2_b2"].copy(), "medium")
        stats_dict["ex_figure2_b2_h"] = run_panel_b2_stats(panel_data["ex_figure2_b2"].copy(), "high")
    if "ex_figure2_c1" in panel_data:
        stats_dict["ex_figure2_c1_m"] = run_panel_c1_stats(panel_data["ex_figure2_c1"].copy(), "medium")
        stats_dict["ex_figure2_c1_h"] = run_panel_c1_stats(panel_data["ex_figure2_c1"].copy(), "high")
    if "ex_figure2_c2" in panel_data:
        stats_dict["ex_figure2_c2_m"] = run_panel_c2_stats(panel_data["ex_figure2_c2"].copy(), "medium")
        stats_dict["ex_figure2_c2_h"] = run_panel_c2_stats(panel_data["ex_figure2_c2"].copy(), "high")
    if "ex_figure2_d1" in panel_data:
        stats_dict["ex_figure2_d1_m"] = run_panel_d1_stats(panel_data["ex_figure2_d1"].copy(), "medium")
        stats_dict["ex_figure2_d1_h"] = run_panel_d1_stats(panel_data["ex_figure2_d1"].copy(), "high")
    if "ex_figure2_d2" in panel_data:
        stats_dict["ex_figure2_d2_m"] = run_panel_d2_stats(panel_data["ex_figure2_d2"].copy(), "medium")
        stats_dict["ex_figure2_d2_h"] = run_panel_d2_stats(panel_data["ex_figure2_d2"].copy(), "high")
    if "ex_figure2_e1" in panel_data:
        stats_dict["ex_figure2_e1_m"] = run_panel_e1_stats(panel_data["ex_figure2_e1"].copy(), "medium")
        stats_dict["ex_figure2_e1_h"] = run_panel_e1_stats(panel_data["ex_figure2_e1"].copy(), "high")
    if "ex_figure2_e2" in panel_data:
        stats_dict["ex_figure2_e2_m"] = run_panel_e2_stats(panel_data["ex_figure2_e2"].copy(), "medium")
        stats_dict["ex_figure2_e2_h"] = run_panel_e2_stats(panel_data["ex_figure2_e2"].copy(), "high")
    if not stats_dict:
        raise ValueError("No panel data found for extended figure 2 statistics.")


    return stats_dict


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_ex_figure2_stat_pipeline(
    data_root: str | Path,
    save_path: str | Path,
) -> pd.DataFrame:
    """
    Run extended figure 2 statistics and save results as a single CSV file.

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
    stats_df = build_ex_figure2_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_ex_figure2_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )

