from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
from scripts.analysis.utils.plot_utils import set_plot_style, plot_rate_point, base_woaff_palette
from scripts.analysis.utils.figure_data_utils import SIZE_ORDER, SPEED_ORDER, FRICTION_ORDER, FIG_SIZE, FIG4_ORDER
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# Panel plotters
# --------------------------------------------------

def plot_panel_a1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='size_type',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="Reward rate per trial",
        yticks=[0.0, 1.0, 2.0],
        yticklabels=["0", "1", "2"],
        xticks=["1280X720", "1920X1080", "2560X1440"],
        xticklabels=["1280\nX720", "1920\nX1080", "2560\nX1440"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 2.1],
        left_set_bound=[0.0, 2.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SIZE_ORDER,
        hue_order = FIG4_ORDER
    )

def plot_panel_a2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[0, 1, 2, 3],
        xticklabels=[".25", ".5", ".75", "1"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 3.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG4_ORDER
    )

def plot_panel_b1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='speed_type',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="Reward rate per trial",
        yticks=[0.0, 1.0, 2.0],
        yticklabels=["0", "1", "2"],
        palette=base_woaff_palette, # Your color palette
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 2.1],
        left_set_bound=[0.0, 2.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SPEED_ORDER,
        hue_order = FIG4_ORDER
    )

def plot_panel_b2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 1.0, 2.0],
        yticklabels=["0", "1", "2"],
        xticks=[0, 1, 2, 3],
        xticklabels=[".25", ".5", ".75", "1"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 2.1],
        left_set_bound=[0.0, 2.0],
        bottom_set_bound=[-0.5, 3.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG4_ORDER
    )

def plot_panel_c1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='friction_type',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="Reward rate per trial",
        yticks=[0.0, 1.0, 2.0],
        yticklabels=["0", "1", "2"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 2.1],
        left_set_bound=[0.0, 2.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=FRICTION_ORDER,
        hue_order = FIG4_ORDER
    )

def plot_panel_c2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 1.5, 3.0],
        yticklabels=["0", "1.5", "3"],
        xticks=[0, 1, 2, 3],
        xticklabels=[".25", ".5", ".75", "1"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 3.1],
        left_set_bound=[0.0, 3.0],
        bottom_set_bound=[-0.5, 3.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG4_ORDER
    )

def plot_panel_d1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df.sort_values('agent_type', ascending=True),
        x_col='prey_num',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="Reward rate per trial",
        yticks=[0.0, 1.0, 2.0],
        yticklabels=["0", "1", "2"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 2.0],
        left_set_bound=[0.0, 2.0],
        bottom_set_bound=[-0.5, 3.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG4_ORDER
    )

def plot_panel_d2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='reward_rate',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 1.0, 2.0],
        yticklabels=["0", "1", "2"],
        xticks=[0, 1, 2, 3],
        xticklabels=[".25", ".5", ".75", "1"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 2.0],
        left_set_bound=[0.0, 2.0],
        bottom_set_bound=[-0.5, 3.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG4_ORDER
    )

# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_extended_figure4(
    data_root: str | Path,
    output_path: str | Path,
) -> None:
    """
    Load panel-ready data for extended figure 1, plot all panels, and save the figure.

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

    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="extended_figure4",
    )
    df_a1 = panel_data.get("ex_figure4_a1", pd.DataFrame())
    df_a2 = panel_data.get("ex_figure4_a2", pd.DataFrame())
    df_b1 = panel_data.get("ex_figure4_b1", pd.DataFrame())
    df_b2 = panel_data.get("ex_figure4_b2", pd.DataFrame())
    df_c1 = panel_data.get("ex_figure4_c1", pd.DataFrame())
    df_c2 = panel_data.get("ex_figure4_c2", pd.DataFrame())
    df_d1 = panel_data.get("ex_figure4_d1", pd.DataFrame())
    df_d2 = panel_data.get("ex_figure4_d2", pd.DataFrame())
    
    plot_panel_a1(df_a1, output_path, 'ex_fig4_a1')
    plot_panel_a2(df_a2, output_path, 'ex_fig4_a2')
    plot_panel_b1(df_b1, output_path, 'ex_fig4_b1')
    plot_panel_b2(df_b2, output_path, 'ex_fig4_b2')
    plot_panel_c1(df_c1, output_path, 'ex_fig4_c1')
    plot_panel_c2(df_c2, output_path, 'ex_fig4_c2')
    plot_panel_d1(df_d1, output_path, 'ex_fig4_d1')
    plot_panel_d2(df_d2, output_path, 'ex_fig4_d2')


def run(data_root: str, output_path: str) -> None:
    plot_extended_figure4(
        data_root=data_root,
        output_path=output_path,
    )
