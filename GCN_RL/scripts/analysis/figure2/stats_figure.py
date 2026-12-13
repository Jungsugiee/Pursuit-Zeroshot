from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import statsmodels.api as sm
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
from scripts.analysis.utils.stats_utils import (save_figure_stats,
                                                perform_unpaired_tests,
                                                compared_paried_performance,
                                                report_model_regression_result)


# --------------------------------------------------
# Panel-specific statistics
# --------------------------------------------------

def run_panel_d_stats(df: pd.DataFrame) -> pd.DataFrame:
    swap_df = df[df['agent_type'] == 'swap-model']
    base_df = df[df['agent_type'] == 'Base-model']
    nogcn_df = df[df['agent_type'] == 'withoutGCN']

    vs_base = compared_paried_performance(
        control_df=base_df,
        exp_df=swap_df,
        value_col="catch_pred",
        group_col="agent_type",
        seed_col="seed",
        test_method="paired_t",
        experiment_tag="fig2_d_swap_vs_base",
    )
    
    vs_nogcn = perform_unpaired_tests(
        control_df=nogcn_df,
        exp_df=base_df,
        value_col="catch_pred",
        group_col="agent_type",
        equal_var=False,
        experiment_tag="fig2_d_base_vs_nogcn",
        inculde_total=True,
    )
    return pd.concat([vs_base, vs_nogcn], ignore_index=True)

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure2_stats(
    data_root: str | Path,
) -> pd.DataFrame:
    """
    Build a combined statistics dataframe for figure 2.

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
        figure_name="figure2",
    )

    stats_dict = {}

    if "figure2_d" in panel_data:
        stats_dict["figure2_d"] = run_panel_d_stats(panel_data["figure2_d"].copy())

    if not stats_dict:
        raise ValueError("No panel data found for figure 2 statistics.")

    return stats_dict


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure2_stat_pipeline(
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
    stats_df = build_figure2_stats(data_root=data_root)
    save_figure_stats(stats_df, save_path=save_path)
    return stats_df

def run(data_root: str, save_path: str) -> None:
    run_figure2_stat_pipeline(
        data_root=data_root,
        save_path=save_path,
    )

