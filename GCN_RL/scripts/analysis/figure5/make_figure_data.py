from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from scripts.analysis.utils.seed_aggregation import (aggregate_data_by_seed, 
                                                     make_affordance_matrix, 
                                                     build_seed_matrices, 
                                                     calculate_heatmap_matrix,
                                                     cosine_similarities_to_reference
                                                     )
from scripts.analysis.utils.figure_data_utils import run_figure_data_pipeline 
from scripts.evaluation.pipeline.common.io_utils import load_shared_data, load_figure_condition_data
# --------------------------------------------------
# Panel builders
# --------------------------------------------------

def make_panel_d_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel d data.
    """

    fig_df = figure_data[f"{figure_name}_number"].copy()
    x_col = "prey_num"
    target_col = "com"
    group_col = [x_col, 'agent_type', 'seed']
    seed_1_df= aggregate_data_by_seed(fig_df, group_col, target_col)    
    return seed_1_df

def make_panel_e_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel e data.
    """

    fig_df = figure_data[f"{figure_name}_number"].copy()
    fig_df = fig_df[fig_df['prey_num']==2]

    x_col = "agent_type"
    target_col = "com"
    group_col = [x_col, 'delta_v', 'seed']
    seed_1_df= aggregate_data_by_seed(fig_df, group_col, target_col)    
    return seed_1_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure5_data(data_root: str | Path) -> dict[str, pd.DataFrame]:
    """
    Build panel-ready datasets for figure 5.

    Parameters
    ----------
    data_root : str or Path
        Root data directory, e.g. "data".

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary with keys:

    """

    figure_data = load_figure_condition_data(
        data_root=Path(data_root) / "generalization" / "figure_data",
        figure_name="figure4",
    )

    c_data = make_panel_d_data('figure4', figure_data)
    d_data = make_panel_e_data('figure4', figure_data)

    output = {
        "figure5_c": c_data,
        "figure5_d": d_data,
    }
    return output


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure5_data_pipeline(
    data_root: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """
    Build and save figure 5 panel-ready data.
    """
    return run_figure_data_pipeline(
        builder_fn=build_figure5_data,
        data_root=data_root,
        output_dir=output_dir,
    )

def run(data_root: str, output_dir: str) -> None:
    run_figure5_data_pipeline(
        data_root=data_root,
        output_dir=output_dir,
    )

