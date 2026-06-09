from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import statsmodels.api as sm
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
from scripts.analysis.utils.stats_utils import (save_figure_stats,
                                                perform_unpaired_tests,
                                                report_model_regression_result,
                                                perform_threshold_test)


# --------------------------------------------------
# Panel-specific statistics
# --------------------------------------------------

def run_panel_d1_stats(df: pd.DataFrame, step=7, threshold=30) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    data_df = df[df['Task_Type'] == "task 1"].copy()
    result_df = perform_threshold_test(
        data=data_df[data_df['Time_Num'] == step],
        target_col="RMSE", 
        threshold=threshold,       
        timestep=step,           
        experiment_tag="fig1_d_task1",
    )
    return result_df

def run_panel_d2_stats(df: pd.DataFrame, step=7, threshold=30) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    data_df = df[df['Task_Type'] == "task 2"].copy()
    result_df = perform_threshold_test(
        data=data_df[data_df['Time_Num'] == step],
        target_col="RMSE", 
        threshold=threshold,       
        timestep=step,           
        experiment_tag="fig1_d_task2",
    )
    return result_df

def run_panel_d3_stats(df: pd.DataFrame, step=7, threshold=30) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    data_df = df[df['Time_Num'] == step].copy()
    result_df = perform_threshold_test(
        data=data_df,
        target_col="RMSE", 
        threshold=threshold,       
        timestep=step,           
        experiment_tag="fig1_d_task2",
    )
    return result_df

def run_panel_e1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel e statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['group'] == "Monkeys"],
        exp_df=df[df['group'] == "GCNRL"],
        value_col='catch',       
        group_col='group',  
        equal_var=False,    
        test_method="permutation",
        experiment_tag="fig1_e_task1",
        inculde_total = True
    )
    return result_df

def run_panel_e2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel e statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['group'] == "Monkeys"],
        exp_df=df[df['group'] == "GCNRL"],
        value_col='catch',       
        group_col='group',  
        equal_var=False,    
        test_method="permutation",
        experiment_tag="fig1_e_task2",
        inculde_total = True
    )
    return result_df


def run_panel_f_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel f statistics.
    """
    df['catch_better'] = df['catch_better'].astype(int)
    result_df = report_model_regression_result(
        df=df,
        formula="catch_better ~ delta_v",
        group_col="seed",
        target_term="delta_v", 
        model_type = "GEE",
        family = sm.families.Binomial(),
        experiment_tag="fig1_f",
    )
    return result_df


# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure1_stats(
    data_root: str | Path,
) -> pd.DataFrame:
    """
    Build a combined statistics dataframe for Figure 1.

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
        figure_name="figure1",
    )

    stats_dict = {}

    if "figure1_d" in panel_data:
        stats_dict["figure1_d3"] = run_panel_d3_stats(panel_data["figure1_d"].copy())

    if "figure1_e1" in panel_data:
        stats_dict["figure1_e1"] = run_panel_e1_stats(panel_data["figure1_e1"].copy())

    if "figure1_e2" in panel_data:
        stats_dict["figure1_e2"] = run_panel_e2_stats(panel_data["figure1_e2"].copy())

    if "figure1_f2" in panel_data:
        stats_dict["figure1_e3"] = run_panel_f_stats(panel_data["figure1_f2"].copy())
    if not stats_dict:
        raise ValueError("No panel data found for Figure 1 statistics.")

    return stats_dict 


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure1_stat_pipeline(
    data_root: str | Path,
    save_path: str | Path,
) -> pd.DataFrame:
    """
    Run Figure 1 statistics and save results as a single CSV file.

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
    stats_df = build_figure1_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_figure1_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )
