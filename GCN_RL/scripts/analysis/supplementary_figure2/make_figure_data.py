from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from scripts.analysis.utils.seed_aggregation import aggregate_data_by_seed
from scripts.analysis.utils.figure_data_utils import run_figure_data_pipeline, FIG2_ORDER, FIG3_ORDER, FIG4_ORDER
from scripts.evaluation.pipeline.common.io_utils import load_figure_condition_data
# --------------------------------------------------
# Panel builders
# --------------------------------------------------

def make_panel_a_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel a data.
    """

    fig_df = figure_data[f"{figure_name}_size"].copy()

    x_col = "size_type"
    target_col = "catch"
    group_col = [x_col, 'agent_type', 'seed']
    seed_df = aggregate_data_by_seed(fig_df, 
                                       group_cols=group_col, 
                                       target_col=target_col)
    return seed_df

def make_panel_b_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel b data.
    """

    fig_df = figure_data[f"{figure_name}_speed"].copy()

    x_col = "speed_type"
    target_col = "catch"
    group_col = [x_col, 'agent_type', 'seed']
    seed_df = aggregate_data_by_seed(fig_df, 
                                       group_cols=group_col, 
                                       target_col=target_col)
    return seed_df

def make_panel_c_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel c data.
    """

    fig_df = figure_data[f"{figure_name}_friction"].copy()

    x_col = "friction_type"
    target_col = "catch"
    group_col = [x_col, 'agent_type', 'seed']
    seed_df = aggregate_data_by_seed(fig_df, 
                                       group_cols=group_col, 
                                       target_col=target_col)
    return seed_df

def make_panel_d_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel d data.
    """

    fig_df = figure_data[f"{figure_name}_number"].copy()

    x_col = "prey_num"
    target_col = "catch"
    group_col = [x_col, 'agent_type', 'seed']
    seed_df = aggregate_data_by_seed(fig_df, 
                                       group_cols=group_col, 
                                       target_col=target_col)
    return seed_df

def make_panel_d_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel d data.
    """

    fig_df = figure_data[f"{figure_name}_number"].copy()

    x_col = "prey_num"
    target_col = "catch"
    group_col = [x_col, 'agent_type', 'seed']
    seed_df = aggregate_data_by_seed(fig_df, 
                                       group_cols=group_col, 
                                       target_col=target_col)
    return seed_df

# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_supp_figure2_data(data_root: str | Path) -> dict[str, pd.DataFrame]:
    """
    Build panel-ready datasets for supplementary Figure 2.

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
        figure_name="figure3",
    )
    a_data = make_panel_a_data('figure3', figure_data)
    b_data = make_panel_b_data('figure3', figure_data)
    c_data = make_panel_c_data('figure3', figure_data)
    d_data = make_panel_d_data('figure3', figure_data)

    output = {
        "supp_figure2_a": a_data,
        "supp_figure2_b": b_data,
        "supp_figure2_c": c_data,
        "supp_figure2_d": d_data,
        "supp_figure2_e": figure_data[f"figure3_number"].copy()
    }
    return output


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_supp_figure2_data_pipeline(
    data_root: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """
    Build and save supplementary figure 2 panel-ready data.
    """
    return run_figure_data_pipeline(
        builder_fn=build_supp_figure2_data,
        data_root=data_root,
        output_dir=output_dir,
    )

def run(data_root: str, output_dir: str) -> None:
    run_supp_figure2_data_pipeline(
        data_root=data_root,
        output_dir=output_dir,
    )
