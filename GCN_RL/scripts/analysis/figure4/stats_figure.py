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

def run_panel_c_stats(
        monkey_data: pd.DataFrame,
        agent_data: pd.DataFrame
    ) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    monkey_vec = make_affordance_matrix(monkey_data,
                                        index_col="scaled_delta_value",
                                        col_col="delta_dist_bin",
                                        value_col="affordance",
                                        all_index= sorted(monkey_data['scaled_delta_value'].unique()),
                                        all_cols= sorted(monkey_data['delta_dist_bin'].unique()))
    monkey_vec = monkey_vec.ravel()
    agent_vec = build_seed_matrices(agent_data,
                                     index_col="scaled_delta_value",
                                     seed_col="seed",
                                     seeds = agent_data['seed'].unique(),
                                     col_col="delta_dist_bin",
                                     value_col="affordance",
                                     all_index= sorted(agent_data['scaled_delta_value'].unique()),
                                     all_cols= sorted(agent_data['delta_dist_bin'].unique()))
    result_df = report_cosine_similarity_stats(ref_vec=monkey_vec, 
                                                agent_vec=agent_vec,
                                                experiment_tag="fig4_c",
                                                n_boot=10000,
                                                n_perm=200000)
    return result_df

def run_panel_d1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch",       
        group_col="agent_type",  
        equal_var=False,    
        experiment_tag="fig4_d1",
        inculde_total = True
    )
    return result_df

def run_panel_d2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel d statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="catch",       
        group_col="delta_value",  
        equal_var=False,    
        experiment_tag="fig4_d2"
    )
    return result_df

def run_panel_e1_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel e statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="agent_type",  
        equal_var=False,    
        experiment_tag="fig4_e1",
        inculde_total = True
    )
    return result_df

def run_panel_e2_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run panel e statistics.
    """
    result_df = perform_unpaired_tests(
        control_df=df[df['agent_type']=="withoutAffd"],
        exp_df=df[df['agent_type']=="Base-model"],
        value_col="reward_rate",       
        group_col="delta_value",  
        equal_var=False,    
        experiment_tag="fig4_e2"
    )
    return result_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure4_stats(
    data_root: str | Path,
) -> pd.DataFrame:
    """
    Build a combined statistics dataframe for figure 4.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing figure panel data.

    Returns
    -------
    pd.DataFrame
        Combined figure-level statistics dataframe.
    """
    shared_data = load_shared_data(
        data_root="outputs",
        file_map={
            "affordance_agent": "preprocess/affordance/agent/agent_affordance_processed.parquet",
            "affordance_monkey": "preprocess/affordance/monkey/monkey_affordance_processed.parquet",
        },
    )
    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="figure4",
    )

    stats_dict = {}

    
    stats_dict["figure4_c"] = run_panel_c_stats(shared_data['affordance_monkey'], shared_data['affordance_agent'])
    if "figure4_d1" in panel_data:
        stats_dict["figure4_d1"] = run_panel_d1_stats(panel_data["figure4_d1"].copy())
    if "figure4_d2" in panel_data:
        stats_dict["figure4_d2"] = run_panel_d2_stats(panel_data["figure4_d2"].copy())
    if "figure4_e1" in panel_data:
        stats_dict["figure4_e1"] = run_panel_e1_stats(panel_data["figure4_e1"].copy())
    if "figure4_e2" in panel_data:
        stats_dict["figure4_e2"] = run_panel_e2_stats(panel_data["figure4_e2"].copy())
    if not stats_dict:
        raise ValueError("No panel data found for figure 4 statistics.")


    return stats_dict


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure4_stat_pipeline(
    data_root: str | Path,
    save_path: str | Path,
) -> pd.DataFrame:
    """
    Run figure 4 statistics and save results as a single CSV file.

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
    stats_df = build_figure4_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_figure4_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )
# --------------------------------------------------
# Example entry point
# --------------------------------------------------

if __name__ == "__main__":
    run(
        data_root="data/analysis/panel_data",
        save_path="analysis/stats/figure4/figure4_stats.csv",
    )