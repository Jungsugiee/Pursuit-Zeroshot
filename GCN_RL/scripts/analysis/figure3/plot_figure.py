from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data, load_shared_data
from scripts.analysis.utils.plot_utils import (set_plot_style, 
                                               plot_rate_point, 
                                               plot_affordance_heatmap, 
                                               base_parallel_palette, 
                                               plot_cosine_similarity, 
                                               plot_violin,
                                               plot_trajectory_comparison)
from scripts.analysis.utils.figure_data_utils import FIG_SIZE, FIG3_ORDER
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# Panel plotters
# --------------------------------------------------


def plot_panel_a1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    plot_violin(
        df,
        x_col="affordance",
        color=base_parallel_palette[2],
        ax=ax,
        xlabel="",
        ylabel="",
        xticks=[0.0, 0.5, 1.0],
        xticklabels=[],
        alpha=0.6,
        save_path=f"{output_path}/{figure_name}.svg",
    )


def plot_panel_a2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    plot_violin(
        df,
        x_col="affordance",
        color=base_parallel_palette[1],
        ax=ax,
        xlabel="",
        ylabel="",
        xticks=[0.0, 0.5, 1.0],
        xticklabels=[],
        alpha=0.6,
        save_path=f"{output_path}/{figure_name}.svg",
    )

def plot_panel_a3(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    plot_violin(
        df,
        x_col="affordance",
        color=base_parallel_palette[0],
        ax=ax,
        xlabel="",
        ylabel="",
        xticks=[0.0, 0.5, 1.0],
        xticklabels=["0", ".5", "1.0"],
        alpha=0.6,
        save_path=f"{output_path}/{figure_name}.svg",
    )

def plot_panel_b(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """    
    plot_trajectory_comparison(
        df,
        colors=base_parallel_palette[::-1],
        labels=["base", None, None],
        show_legend=False,
        xlabel="Screen X (Pixels)",
        ylabel="Screen Y (Pixels)",
        line_width=6,
        dash_pattern=[1,1.5],
        point_size=[300, 200],
        save_path=f"{output_path}/{figure_name}.svg",
    )

def plot_panel_c(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df.sort_values('agent_type', ascending=True),
        x_col='prey_num',
        y_col='catch_better',
        hue_col="agent_type",
        xlabel="",
        ylabel="Rate of higher reward \n prey capture",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_parallel_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 3.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG3_ORDER
    )


# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_figure3(
    data_root: str | Path,
    output_path: str | Path,
) -> None:
    """
    Load panel-ready data for figure 3, plot all panels, and save the figure.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing panel-ready figure data.
        Example:
            scripts/analysis/figure_data
    output_path : str or Path
        Output figure path.
    """
    set_plot_style()

    shared_data = load_shared_data(
        data_root="data",
        file_map={
            "trajectory": "examples/figure3_trajectory_data.parquet",
        },
    )

    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="figure3",
    )
    
    df_a1 = panel_data.get("figure3_a1", pd.DataFrame())
    df_a2 = panel_data.get("figure3_a2", pd.DataFrame())
    df_a3 = panel_data.get("figure3_a3", pd.DataFrame())
    df_b = shared_data['trajectory']
    df_c = panel_data.get("figure3_c", pd.DataFrame())
    
    plot_panel_a1(df_a1, output_path, 'figure3_a1')
    plot_panel_a2(df_a2, output_path, 'figure3_a2')
    plot_panel_a3(df_a3, output_path, 'figure3_a3')
    plot_panel_b(df_b, output_path, 'figure3_b')
    plot_panel_c(df_c, output_path, 'figure3_c')

def run(data_root: str, output_path: str) -> None:
    plot_figure3(
        data_root=data_root,
        output_path=output_path,
    )

