from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from scripts.analysis.utils.seed_aggregation import aggregate_catch_better
from scripts.evaluation.pipeline.affordance.make_agent_affordance_data import build_affordance_dataframe
from scripts.analysis.utils.figure_data_utils import run_figure_data_pipeline 
from scripts.evaluation.pipeline.common.io_utils import (load_figure_condition_data, 
                                                         make_file_dict)
# --------------------------------------------------
# Panel builders
# --------------------------------------------------

def make_panel_a_data(
    base_data: Dict[str, pd.DataFrame],
    medium_data: Dict[str, pd.DataFrame],
    high_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel a data for figure 3.
    """
    base_affordance, _ = build_affordance_dataframe(base_data, "prey2", "Base-model")
    medium_affordance, _ = build_affordance_dataframe(medium_data, "prey2", "Medium-model")
    high_affordance, _ = build_affordance_dataframe(high_data, "prey2", "High-model")

    return base_affordance, medium_affordance, high_affordance

def make_panel_c_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel c data for figure 3.
    """

    fig_df = figure_data[f"{figure_name}_number"].copy()

    x_col = "prey_num"
    target_col = "catch_better"
    group_col = [x_col, 'agent_type', 'seed']
    seed_1_df, _ = aggregate_catch_better(fig_df, 
                                          x_col=x_col,
                                          group_cols=group_col, 
                                          target_col=target_col, 
                                          filter_value=5)    
    return seed_1_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure3_data(data_root: str | Path) -> dict[str, pd.DataFrame]:
    """
    Build panel-ready datasets for figure 3.

    Parameters
    ----------
    data_root : str or Path
        Root data directory, e.g. "data".

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary with keys:

    """
    base_dict = make_file_dict("outputs/test_runs/gcn_rl")
    medium_dict = make_file_dict("outputs/test_runs/medium")
    high_dict = make_file_dict("outputs/test_runs/high")

    figure_data = load_figure_condition_data(
        data_root=Path(data_root) / "generalization" / "figure_data",
        figure_name="figure3",
    )

    a1_data, a2_data, a3_data = make_panel_a_data(base_dict, medium_dict, high_dict)
    c_data = make_panel_c_data('figure3', figure_data)

    output = {
        "figure3_a1": a1_data,
        "figure3_a2": a2_data,
        "figure3_a3": a3_data,
        "figure3_c": c_data,
    }
    return output


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure3_data_pipeline(
    data_root: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """
    Build and save figure 3 panel-ready data.
    """
    return run_figure_data_pipeline(
        builder_fn=build_figure3_data,
        data_root=data_root,
        output_dir=output_dir,
    )
def run(data_root: str, output_dir: str) -> None:
    run_figure3_data_pipeline(
        data_root=data_root,
        output_dir=output_dir,
    )
    
