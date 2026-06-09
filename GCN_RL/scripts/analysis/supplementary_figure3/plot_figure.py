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

def plot_panel_a(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel a.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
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
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SIZE_ORDER,
        hue_order = FIG4_ORDER
    )


def plot_panel_b(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel b.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='speed_type',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=SPEED_ORDER,
        hue_order = FIG4_ORDER
    )

def plot_panel_c(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df,
        x_col='friction_type',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        value_order=FRICTION_ORDER,
        hue_order = FIG4_ORDER
    )

def plot_panel_d(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df.sort_values('agent_type', ascending=True),
        x_col='prey_num',
        y_col='catch',
        hue_col="agent_type",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        palette=base_woaff_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        ylim=[0.0, 1.1],
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 4.0],
        line_width=2,
        capsize=0.2,
        hue_order = FIG4_ORDER
    )

# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_supplementary_figure3(
    data_root: str | Path,
    output_path: str | Path,
) -> None:
    """
    Load panel-ready data for supplementary figure 3, plot all panels, and save the figure.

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
        figure_name="supplementary_figure3",
    )
    df_a = panel_data.get("supp_figure3_a", pd.DataFrame())
    df_b = panel_data.get("supp_figure3_b", pd.DataFrame())
    df_c = panel_data.get("supp_figure3_c", pd.DataFrame())
    df_d = panel_data.get("supp_figure3_d", pd.DataFrame())
    
    plot_panel_a(df_a, output_path, 'supp_fig3_a')
    plot_panel_b(df_b, output_path, 'supp_fig3_b')
    plot_panel_c(df_c, output_path, 'supp_fig3_c')
    plot_panel_d(df_d, output_path, 'supp_fig3_d')


def run(data_root: str, output_path: str) -> None:
    plot_supplementary_figure3(
        data_root=data_root,
        output_path=output_path,
    )
