from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data, load_shared_data
from scripts.analysis.utils.plot_utils import (set_plot_style, 
                                               plot_rate_point, 
                                               plot_affordance_heatmap, 
                                               base_woaff_palette, 
                                               plot_cosine_similarity, 
                                               plot_trajectory_comparison)
from scripts.analysis.utils.figure_data_utils import SIZE_ORDER, SPEED_ORDER, FRICTION_ORDER, FIG_SIZE, FIG2_ORDER, FIG3_ORDER, FIG4_ORDER
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# Panel plotters
# --------------------------------------------------

def plot_panel_b(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """    
    plot_trajectory_comparison(
        df,
        colors=base_woaff_palette[::-1],
        labels=["base", None, None],
        show_legend=False,
        xlabel="Screen X (Pixels)",
        ylabel="Screen Y (Pixels)",
        line_width=6,
        dash_pattern=[1,1.5],
        point_size=[300, 200],
        save_path=f"{output_path}/{figure_name}.svg",
    )
    

def plot_panel_c1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    plot_affordance_heatmap(
        df,
        ax=ax,
        xlabel="",
        ylabel="",
        xticks=[0, 10, 20],
        xticklabels=[],
        yticks=[0, 4.5, 9],
        yticklabels=[],
        reverse_y=True,
        save_path=f"{output_path}/{figure_name}.svg",
    )


def plot_panel_c2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    plot_affordance_heatmap(
        df,
        ax=ax,
        xlabel="",
        ylabel="",
        xticks=[0, 10, 20],
        xticklabels=[],
        yticks=[0, 4.5, 9],
        yticklabels=[],
        reverse_y=True,
        save_path=f"{output_path}/{figure_name}.svg",
    )

def plot_panel_c3(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c3.
    """

    fig, ax = plot_cosine_similarity(
        df,
        value_col="cos_sim",        
        ci=95,
        n_boot=10000,
        rng_seed=0,
        fig_width=2.5,
        fig_height=2.5,
        save_path=f"{output_path}/{figure_name}.svg",
    )


def plot_panel_d1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(2.5, 3))
    plot_rate_point(
        df.sort_values('agent_type', ascending=False),
        x_col='agent_type',
        y_col='catch',
        hue_col="agent_type",
        plot_type="bar",
        xlabel="",
        ylabel="Success Rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[],
        xticklabels=[],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 1.0],
        line_width=1,
        hue_order = FIG4_ORDER
    )

def plot_panel_d2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(2.5, 2))
    plot_rate_point(
        df,
        x_col='delta_value',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[],
        xticklabels=[],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        font_size=10,
        line_width=1,
        capsize=0.1,
        hue_order = FIG4_ORDER,
    )

def plot_panel_e1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e.
    """
    fig, ax = plt.subplots(figsize=(2.5, 3))
    plot_rate_point(
        df.sort_values('agent_type', ascending=False),
        x_col='agent_type',
        y_col='reward_rate',
        hue_col="agent_type",
        plot_type="bar",
        xlabel="",
        ylabel="Reward rate per trial",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[],
        xticklabels=[],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 1.0],
        line_width=1,
        hue_order = FIG4_ORDER
    )

def plot_panel_e2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e.
    """
    fig, ax = plt.subplots(figsize=(2.5, 2))
    plot_rate_point(
        df,
        x_col='delta_value',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[],
        xticklabels=[],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        font_size=10, 
        line_width=1,
        capsize=0.1,
        hue_order = FIG4_ORDER,
    )

# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_figure4(
    data_root: str | Path,
    output_path: str | Path,
) -> None:
    """
    Load panel-ready data for figure 4, plot all panels, and save the figure.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing panel-ready figure data.
        Example:
            scripts/analysis/figure_data
    output_path : str or Path
        Output figure path.
    """
    set_plot_style(font_size=12)

    shared_data = load_shared_data(
        data_root="data",
        file_map={
            "trajectory": "examples/figure4_trajectory_data.parquet",
        },
    )
    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="figure4",
    )
    df_b = shared_data['trajectory']
    df_c1 = panel_data.get("figure4_c1", pd.DataFrame())
    df_c2 = panel_data.get("figure4_c2", pd.DataFrame())
    df_c3 = panel_data.get("figure4_c3", pd.DataFrame())
    df_d1 = panel_data.get("figure4_d1", pd.DataFrame())
    df_d2 = panel_data.get("figure4_d2", pd.DataFrame())
    df_e1 = panel_data.get("figure4_e1", pd.DataFrame())
    df_e2 = panel_data.get("figure4_e2", pd.DataFrame())
    
    plot_panel_b(df_b, output_path, 'figure4_b')
    plot_panel_c1(df_c1, output_path, 'figure4_c1')
    plot_panel_c2(df_c2, output_path, 'figure4_c2')
    plot_panel_c3(df_c3, output_path, 'figure4_c3')
    plot_panel_d1(df_d1, output_path, 'figure4_d1')
    plot_panel_d2(df_d2, output_path, 'figure4_d2')
    plot_panel_e1(df_e1, output_path, 'figure4_e1')
    plot_panel_e2(df_e2, output_path, 'figure4_e2')

def run(data_root: str, output_path: str) -> None:
    plot_figure4(
        data_root=data_root,
        output_path=output_path,
    )
    
