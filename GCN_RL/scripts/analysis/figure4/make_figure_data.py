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

def make_panel_c_data(
        monkey_data: pd.DataFrame,
        agent_data: pd.DataFrame
    ) -> pd.DataFrame:
    """
    Build panel c data for figure 4.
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

    seed_1_df = calculate_heatmap_matrix(monkey_data,
                                         index_col="scaled_delta_value",
                                         columns_col="delta_dist_bin",
                                         values_col="affordance",
                                         )
    seed_2_df = calculate_heatmap_matrix(agent_data,
                                         index_col="scaled_delta_value",
                                         columns_col="delta_dist_bin",
                                         values_col="affordance",
                                         )
    seed_3_df = cosine_similarities_to_reference(ref_vec=monkey_vec,
                                                 seed_to_mat=agent_vec)
    return seed_1_df, seed_2_df, seed_3_df

def make_panel_d_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel d data for figure 4.
    """

    fig_df = figure_data[f"{figure_name}_uncatchable"].copy()

    x_col = "agent_type"
    target_col = "catch"
    group_col = [x_col, 'seed']
    seed_1_df= aggregate_data_by_seed(fig_df, group_col, target_col)    
    seed_2_df= aggregate_data_by_seed(fig_df, [x_col, 'delta_value', 'seed'], target_col)  
    return seed_1_df, seed_2_df

def make_panel_e_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel e data for figure 4.
    """

    fig_df = figure_data[f"{figure_name}_uncatchable"].copy()

    x_col = "agent_type"
    target_col = "reward_rate"
    group_col = [x_col, 'seed']
    seed_1_df= aggregate_data_by_seed(fig_df, group_col, target_col)    
    seed_2_df= aggregate_data_by_seed(fig_df, [x_col, 'delta_value', 'seed'], target_col)  
    return seed_1_df, seed_2_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure4_data(data_root: str | Path) -> dict[str, pd.DataFrame]:
    """
    Build panel-ready datasets for figure 4.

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
            "affordance_agent": "affordance/agent/agent_affordance_processed.parquet",
            "affordance_monkey": "affordance/monkey/monkey_affordance_processed.parquet",
        },
    )

    figure_data = load_figure_condition_data(
        data_root=Path(data_root) / "generalization" / "figure_data",
        figure_name="figure4",
    )

    c1_data, c2_data, c3_data = make_panel_c_data(shared_data['affordance_monkey'], shared_data['affordance_agent'])
    d1_data, d2_data = make_panel_d_data('figure4', figure_data)
    e1_data, e2_data = make_panel_e_data('figure4', figure_data)

    output = {
        "figure4_c1": c1_data,
        "figure4_c2": c2_data,
        "figure4_c3": c3_data,
        "figure4_d1": d1_data,
        "figure4_d2": d2_data,
        "figure4_e1": e1_data,
        "figure4_e2": e2_data,
    }
    return output


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure4_data_pipeline(
    data_root: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """
    Build and save figure 4 panel-ready data.
    """
    return run_figure_data_pipeline(
        builder_fn=build_figure4_data,
        data_root=data_root,
        output_dir=output_dir,
    )

def run(data_root: str, output_dir: str) -> None:
    run_figure4_data_pipeline(
        data_root=data_root,
        output_dir=output_dir,
    )
