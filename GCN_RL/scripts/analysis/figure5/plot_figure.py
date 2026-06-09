from pathlib import Path
from typing import Dict
import seaborn as sns 
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data, load_shared_data
from scripts.analysis.utils.plot_utils import (set_plot_style, 
                                               plot_rate_point, 
                                               base_woaff_palette)
from scripts.analysis.utils.figure_data_utils import SIZE_ORDER, SPEED_ORDER, FRICTION_ORDER, FIG_SIZE, FIG2_ORDER, FIG3_ORDER, FIG4_ORDER
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# Plot helper
# --------------------------------------------------

agent_grad = ["#fdddbf", "#ff9d00"]
prey4_grad = ["#eadcff", "#635090"]
prey5_grad = ["#b1eeeb","#46a2a0"]
agent_cmap = LinearSegmentedColormap.from_list("agent_grad", agent_grad)
prey4_cmap = LinearSegmentedColormap.from_list("prey4_grad", prey4_grad)
prey5_cmap = LinearSegmentedColormap.from_list("prey5_grad", prey5_grad)

# --------------------------------------------------
# Panel plotters
# --------------------------------------------------

def plot_panel_a(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """    
    fig, ax = plt.subplots(figsize=(4, 2.5))
    ax = sns.scatterplot(data=df, x='p1_x', y='p1_y', hue="time_step", size='time_step', sizes=(5, 100), legend=False, palette=prey5_cmap, marker="s", linewidth=.1)
    ax = sns.scatterplot(data=df, x='p2_x', y='p2_y', hue="time_step", size='time_step', sizes=(5, 100), legend=False, palette=prey4_cmap, marker="s", linewidth=.1)
    ax = sns.scatterplot(data=df, x='a_x', y='a_y', hue="time_step", size='time_step', sizes=(5, 100), legend=False, palette=agent_cmap, linewidth=.1)
    ax.set_xlabel('X', fontsize=16)
    ax.set_ylabel('Y', fontsize=16)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.gca().invert_yaxis()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['top'].set_linewidth(1.5)
    ax.spines['right'].set_linewidth(1.5)
    ax = sns.scatterplot(data=df, x='p1_x', y='p1_y', hue="time_step", size='time_step', sizes=(5, 100), legend=False, palette=prey5_cmap, marker="s", linewidth=.1)
    ax = sns.scatterplot(data=df, x='p2_x', y='p2_y', hue="time_step", size='time_step', sizes=(5, 100), legend=False, palette=prey4_cmap, marker="s", linewidth=.1)
    ax = sns.scatterplot(data=df, x='a_x', y='a_y', hue="time_step", size='time_step', sizes=(5, 100), legend=False, palette=agent_cmap, linewidth=.1)
    ax.set_xlabel('X', fontsize=16)
    ax.set_ylabel('Y', fontsize=16)
    ax.set_xticks([])
    ax.set_yticks([])
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_visible(True)
    plt.gca().invert_yaxis()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    ax.spines['top'].set_linewidth(1.5)
    ax.spines['right'].set_linewidth(1.5)
    plt.savefig(f"{output_path}/{figure_name}.svg", format="svg", bbox_inches='tight')

def plot_panel_b(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """    
    fig, ax = plt.subplots(figsize=(4, 2.5))
    ax=sns.lineplot(x='time_step', y='p1_attn', data=df, c=prey5_grad[-1], alpha=.7, linewidth=2) 
    ax=sns.lineplot(x='time_step', y='p2_attn', data=df, c=prey4_grad[-1], alpha=.7, linewidth=2) 

    ax.set_xlabel('Time (frames)', fontsize=16)
    ax.set_ylabel('Affordance (0 -1)', fontsize=16)
    ax.set_yticks([0, 1])
    ax.set_xticks([0, 50, 100, 150])
    ax.tick_params(axis='x', direction='out')
    ax.tick_params(axis='y', direction='out')
    sns.despine(offset=5, trim=True)
    plt.savefig(f"{output_path}/{figure_name}.svg", format="svg", bbox_inches='tight')
    

def plot_panel_c(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(3.5, 3))
    plot_rate_point(
        df,
        x_col='prey_num',
        y_col='com',
        hue_col="agent_type",
        plot_type="bar",
        xlabel="Number of Preys",
        ylabel="# of Change of mind",
        yticks=[0.0, 30],
        yticklabels=["0", "30"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        ylim=[0, 30],
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 30.0],
        bottom_set_bound = [-0.5, 4.0],
        hue_order = FIG4_ORDER,
    )

def plot_panel_d(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(3.5, 3))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='com',
        hue_col="agent_type",
        plot_type="bar",
        ylabel="",
        xlabel="Differene in Rewards",
        yticks=[0.0, 30],
        yticklabels=["0", "30"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0, 30],
        left_set_bound=[0.0, 30.0],
        bottom_set_bound = [-0.5, 4.0],
        hue_order = FIG4_ORDER,
    )

# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_figure5(
    data_root: str | Path,
    output_path: str | Path,
) -> None:
    """
    Load panel-ready data for figure 5, plot all panels, and save the figure.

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
            "trajectory": "examples/figure5_affordance_trajectory_data.parquet",
        },
    )
    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="figure5",
    )
    df_a = shared_data['trajectory']
    df_c = panel_data.get("figure5_c", pd.DataFrame())
    df_d = panel_data.get("figure5_d", pd.DataFrame())
    
    plot_panel_a(df_a, output_path, 'figure5_a')
    plot_panel_b(df_a, output_path, 'figure5_b')
    plot_panel_c(df_c, output_path, 'figure5_c')
    plot_panel_d(df_d, output_path, 'figure5_d')

def run(data_root: str, output_path: str) -> None:
    plot_figure5(
        data_root=data_root,
        output_path=output_path,
    )
