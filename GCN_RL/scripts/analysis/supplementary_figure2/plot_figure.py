from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data
from scripts.analysis.utils.plot_utils import set_plot_style, plot_rate_point, plot_rate_point_with_gee, base_parallel_palette
from scripts.analysis.utils.figure_data_utils import SIZE_ORDER, SPEED_ORDER, FRICTION_ORDER, FIG_SIZE, FIG3_ORDER
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# Panel plotters
# --------------------------------------------------

def plot_panel_a(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """
    fig, ax = plt.subplots(figsize=(3, 4))
    plot_rate_point(
        df,
        x_col='size_type',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=["1280X720", "1920X1080", "2560X1440"],
        xticklabels=["1280\nX720", "1920\nX1080", "2560\nX1440"],
        palette=base_parallel_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SIZE_ORDER,
        hue_order = FIG3_ORDER
    )


def plot_panel_b(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(3, 4))
    plot_rate_point(
        df,
        x_col='speed_type',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_parallel_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SPEED_ORDER,
        hue_order = FIG3_ORDER
    )

def plot_panel_c(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(3, 4))
    plot_rate_point(
        df,
        x_col='friction_type',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_parallel_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=FRICTION_ORDER,
        hue_order = FIG3_ORDER
    )

def plot_panel_d(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(3, 4))
    plot_rate_point(
        df,
        x_col='prey_num',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_parallel_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 4.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG3_ORDER
    )

def plot_panel_e1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e.
    """
    plot_rate_point_with_gee(
        df=df,
        x_col="prey_num",
        y_col="com",
        hue_col="agent_type",
        plot_type="point",
        palette=base_parallel_palette,
        xlabel="Number of prey",
        ylabel="Expected\n # of Change of mind",
        ylim=(0.0, 50),  
        gee_formula="com ~ prey_num + C(agent_type)",
        gee_family="poisson",
        group_col="seed",
        show_pred_by_hue=True,
        xticks=[2, 3, 4, 5],
        xticklabels=[2, 3, 4, 5],
        left_set_bound=[0, 50],
        bottom_set_bound=[0.8, 5],
        line_width=1.5,
        show_legend=True,
        save_path=f"{output_path}/{figure_name}.svg",
        hue_order = FIG3_ORDER    
    )

def plot_panel_e2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e.
    """
    df['catch'] = df['catch'].astype(int)
    plot_rate_point_with_gee(
        df=df,
        x_col="prey_num",
        y_col="catch",
        hue_col="agent_type",
        plot_type="point",
        palette=base_parallel_palette,
        xlabel="Number of prey",
        ylabel="Predicted\nSuccess probability",
        ylim=(0.0, None),  
        gee_formula="catch ~ prey_num + C(agent_type)",
        gee_family="binomial",
        group_col="seed",
        show_pred_by_hue=True,
        xticks=[1, 2, 3, 4, 5],
        xticklabels=[1, 2, 3, 4, 5],
        yticks=[0.0, 0.5, 1.0], 
        yticklabels=[0.0, 0.5, 1.0],
        left_set_bound=[0, 1.0],
        bottom_set_bound=[0.8, 5.0],
        line_width=1.5,
        show_legend=True,
        save_path=f"{output_path}/{figure_name}.svg",
        hue_order = FIG3_ORDER    
    )

def plot_panel_e3(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e.
    """
    df['catch'] = df['catch'].astype(int)
    prey_fixed = float(np.median(df['prey_num']))
    plot_rate_point_with_gee(
        df=df,
        x_col="com",
        y_col="catch",
        hue_col="agent_type",
        plot_type="point",
        palette=base_parallel_palette,
        xlabel="# of Change of mind",
        ylabel="Predicted\nSuccess probability",
        ylim=(0.0, None),  
        gee_formula="catch ~ prey_num + com*C(agent_type)",
        gee_family="binomial",
        group_col="seed",
        pred_x_col="com",
        pred_x_values=np.linspace(df["com"].min(), df["com"].max(), 120),
        fixed_vals={"prey_num": prey_fixed},
        show_pred_by_hue=True,
        xticks=[0, 50, 100],
        xticklabels=["", 50, 100],
        yticks=[0.0, 0.5, 1.0], 
        yticklabels=[0.0, 0.5, 1.0],
        xlim=[0,100],
        left_set_bound=[0, 1.0],
        bottom_set_bound=[0, 100],
        line_width=1.5,
        show_legend=True,
        save_path=f"{output_path}/{figure_name}.svg",
        hue_order = FIG3_ORDER    
    )
# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_supplementary_figure2(
    data_root: str | Path,
    output_path: str | Path,
) -> None:
    """
    Load panel-ready data for supplementary figure 2, plot all panels, and save the figure.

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
        figure_name="supplementary_figure2",
    )
    df_a = panel_data.get("supp_figure2_a", pd.DataFrame())
    df_b = panel_data.get("supp_figure2_b", pd.DataFrame())
    df_c = panel_data.get("supp_figure2_c", pd.DataFrame())
    df_d = panel_data.get("supp_figure2_d", pd.DataFrame())
    df_e = panel_data.get("supp_figure2_e", pd.DataFrame())
    
    plot_panel_a(df_a, output_path, 'supp_fig2_a')
    plot_panel_b(df_b, output_path, 'supp_fig2_b')
    plot_panel_c(df_c, output_path, 'supp_fig2_c')
    plot_panel_d(df_d, output_path, 'supp_fig2_d')
    plot_panel_e1(df_e, output_path, 'supp_fig2_e1')
    plot_panel_e2(df_e, output_path, 'supp_fig2_e2')
    plot_panel_e3(df_e, output_path, 'supp_fig2_e3')


def run(data_root: str, output_path: str) -> None:
    plot_supplementary_figure2(
        data_root=data_root,
        output_path=output_path,
    )
