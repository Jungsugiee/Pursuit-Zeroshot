from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from scripts.analysis.utils.seed_aggregation import aggregate_data_by_seed, aggregate_catch_better
from scripts.analysis.utils.figure_data_utils import run_figure_data_pipeline, FIG2_ORDER, FIG3_ORDER, FIG4_ORDER
from scripts.evaluation.pipeline.common.io_utils import load_shared_data, load_figure_condition_data
# --------------------------------------------------
# Panel builders
# --------------------------------------------------


def make_panel_a_data(
    shared_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel a data for ex Figure 2.
    """
    # filtered data within 10 timesteps
    df = shared_data['prediction'].copy()
    df = df[df['Time_Num']<11]
    
    prediction1 = df[(df['agent'].isin(FIG4_ORDER)) & (df['Task_Type'] == "task 1")]
    prediction2 = df[(df['agent'].isin(FIG4_ORDER)) & (df['Task_Type'] == "task 2")]

    return prediction1, prediction2

def make_panel_b_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel b data for ex Figure 3.
    """

    fig_df = figure_data[f"{figure_name}_size"].copy()

    x_col = "size_type"
    target_col = "catch_better"
    group_col = [x_col, 'agent_type', 'seed']
    seed_1_df, seed_2_df = aggregate_catch_better(fig_df, 
                                                  x_col=x_col, 
                                                  group_cols=group_col, 
                                                  target_col=target_col, 
                                                  filter_value="2560X1440")    
    return seed_1_df, seed_2_df

def make_panel_c_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel c data for ex Figure 2.
    """
    
    fig_df = figure_data[f"{figure_name}_speed"].copy()

    x_col = "speed_type"
    target_col = "catch_better"
    group_col = [x_col, 'agent_type', 'seed']
    seed_1_df, seed_2_df = aggregate_catch_better(fig_df, 
                                                  x_col=x_col, 
                                                  group_cols=group_col, 
                                                  target_col=target_col, 
                                                  filter_value="10-14")    
    return seed_1_df, seed_2_df

def make_panel_d_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel d data for ex Figure 2.
    """

    fig_df = figure_data[f"{figure_name}_friction"].copy()

    x_col = "friction_type"
    target_col = "catch_better"
    group_col = [x_col, 'agent_type', 'seed']
    seed_1_df, seed_2_df = aggregate_catch_better(fig_df, 
                                                  x_col=x_col, 
                                                  group_cols=group_col, 
                                                  target_col=target_col, 
                                                  filter_value='$\\mu$ - 0.1')    
    return seed_1_df, seed_2_df

def make_panel_e_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel e data for ex Figure 1.
    """

    fig_df = figure_data[f"{figure_name}_number"].copy()

    x_col = "prey_num"
    target_col = "catch_better"
    group_col = [x_col, 'agent_type', 'seed']
    seed_1_df, seed_2_df = aggregate_catch_better(fig_df, 
                                                  x_col=x_col, 
                                                  group_cols=group_col, 
                                                  target_col=target_col, 
                                                  filter_value=5)    
    return seed_1_df, seed_2_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_ex_figure3_data(data_root: str | Path) -> dict[str, pd.DataFrame]:
    """
    Build panel-ready datasets for extended figure 2.

    Parameters
    ----------
    data_root : str or Path
        Root data directory, e.g. "data".

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary with keys:

    """
    shared_data = load_shared_data(
        data_root=data_root,
        file_map={
            "prediction": "prediction/prediction_metrics/all_prediction_metrics.parquet",
        },
    )

    figure_data = load_figure_condition_data(
        data_root=Path(data_root) / "generalization" / "figure_data",
        figure_name="figure4",
    )
   
    a1_data, a2_data = make_panel_a_data(shared_data)
    b1_data, b2_data = make_panel_b_data('figure4', figure_data)
    c1_data, c2_data = make_panel_c_data('figure4', figure_data)
    d1_data, d2_data = make_panel_d_data('figure4', figure_data)
    e1_data, e2_data = make_panel_e_data('figure4', figure_data)
    
    output = {
        "ex_figure3_a1": a1_data,
        "ex_figure3_a2": a2_data,
        "ex_figure3_b1": b1_data,
        "ex_figure3_b2": b2_data,
        "ex_figure3_c1": c1_data,
        "ex_figure3_c2": c2_data,
        "ex_figure3_d1": d1_data,
        "ex_figure3_d2": d2_data,
        "ex_figure3_e1": e1_data,
        "ex_figure3_e2": e2_data,
    }
    return output


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_ex_figure3_data_pipeline(
    data_root: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """
    Build and save extended figure 1 panel-ready data.
    """
    return run_figure_data_pipeline(
        builder_fn=build_ex_figure3_data,
        data_root=data_root,
        output_dir=output_dir,
    )

def run(data_root: str, output_dir: str) -> None:
    run_ex_figure3_data_pipeline(
        data_root=data_root,
        output_dir=output_dir,
    )

