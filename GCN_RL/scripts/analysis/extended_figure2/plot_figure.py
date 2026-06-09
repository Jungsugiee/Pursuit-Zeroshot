from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
from scripts.analysis.utils.plot_utils import set_plot_style, plot_rate_point, plot_rmse_trend, base_parallel_palette, base_parallel_palette, base_woaff_palette
from scripts.analysis.utils.figure_data_utils import SIZE_ORDER, SPEED_ORDER, FRICTION_ORDER, FIG_SIZE, FIG3_ORDER, FIG4_ORDER
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# Panel plotters
# --------------------------------------------------

def plot_panel_a(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel A.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rmse_trend(df.sort_values('agent', ascending=True), 
                    "Time_Num",
                    "RMSE",
                    "agent",
                    palette=base_parallel_palette,
                    ax=ax,
                    yticks = [0, 30, 60],
                    show_legend=False,
                    font_size=21,
                    line_width=2,
                    cap_size=0.3,
                    save_path=f"{output_path}/{figure_name}.svg"
                    )

def plot_panel_b1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='size_type',
        y_col='catch_better',
        hue_col="agent_type",
        xlabel="",
        ylabel="Rate of higher reward \n prey capture",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=["1280X720", "1920X1080", "2560X1440"],
        xticklabels=["1280\nX720", "1920\nX1080", "2560\nX1440"],
        palette=base_parallel_palette, # Your color palette
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SIZE_ORDER,
        hue_order = FIG3_ORDER
    )

def plot_panel_b2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='catch_better',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[0, 1, 2, 3],
        xticklabels=[".25", ".5", ".75", "1"],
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

def plot_panel_c1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='speed_type',
        y_col='catch_better',
        hue_col="agent_type",
        xlabel="",
        ylabel="Rate of higher reward \n prey capture",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_parallel_palette, # Your color palette
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SPEED_ORDER,
        hue_order = FIG3_ORDER
    )

def plot_panel_c2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='catch_better',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[0, 1, 2, 3],
        xticklabels=[".25", ".5", ".75", "1"],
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

def plot_panel_d1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='friction_type',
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
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=FRICTION_ORDER,
        hue_order = FIG3_ORDER
    )

def plot_panel_d2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='delta_v',
        y_col='catch_better',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[0, 1, 2, 3],
        xticklabels=[".25", ".5", ".75", "1"],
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

def plot_panel_e1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e.
    """
    
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='agent_type',
        y_col='catch_pred',
        hue_col="agent_type",
        plot_type="bar",
        xlabel="",
        ylabel="Success Rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[0, 1, 2],
        xticklabels=["", "", ""],
        palette=base_parallel_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order = FIG3_ORDER,
        hue_order = FIG3_ORDER
    )

def plot_panel_e2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='greatest_value',
        y_col='catch_pred',
        hue_col="agent_type",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[0, 1, 2, 3, 4],
        xticklabels=["0", ".25", ".5", ".75", "1"],
        palette=base_parallel_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 4.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG3_ORDER
    )

# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_extended_figure2(
    data_root: str | Path,
    output_path: str | Path,
) -> None:
    """
    Load panel-ready data for extended figure 2, plot all panels, and save the figure.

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

    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="extended_figure2",
    )
    df_a1 = panel_data.get("ex_figure2_a1", pd.DataFrame())
    df_a2 = panel_data.get("ex_figure2_a2", pd.DataFrame())
    df_b1 = panel_data.get("ex_figure2_b1", pd.DataFrame())
    df_b2 = panel_data.get("ex_figure2_b2", pd.DataFrame())
    df_c1 = panel_data.get("ex_figure2_c1", pd.DataFrame())
    df_c2 = panel_data.get("ex_figure2_c2", pd.DataFrame())
    df_d1 = panel_data.get("ex_figure2_d1", pd.DataFrame())
    df_d2 = panel_data.get("ex_figure2_d2", pd.DataFrame())
    df_e1 = panel_data.get("ex_figure2_e1", pd.DataFrame())
    df_e2 = panel_data.get("ex_figure2_e2", pd.DataFrame())
    
    plot_panel_a(df_a1, output_path, 'ex_fig2_a1')
    plot_panel_a(df_a2, output_path, 'ex_fig2_a2')
    plot_panel_b1(df_b1, output_path, 'ex_fig2_b1')
    plot_panel_b2(df_b2, output_path, 'ex_fig2_b2')
    plot_panel_c1(df_c1, output_path, 'ex_fig2_c1')
    plot_panel_c2(df_c2, output_path, 'ex_fig2_c2')
    plot_panel_d1(df_d1, output_path, 'ex_fig2_d1')
    plot_panel_d2(df_d2, output_path, 'ex_fig2_d2')
    plot_panel_e1(df_e1, output_path, 'ex_fig2_e1')
    plot_panel_e2(df_e2, output_path, 'ex_fig2_e2')

def run(data_root: str, output_path: str) -> None:
    plot_extended_figure2(
        data_root=data_root,
        output_path=output_path,
    )
