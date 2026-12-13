from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data, load_shared_data
from scripts.analysis.utils.plot_utils import (set_plot_style, 
                                               plot_rate_point, 
                                               plot_rmse_trend, 
                                               base_task12_palette,
                                               base_monkey_palette, 
                                               base_rs_palette,
                                               plot_facet, 
                                               plot_trajectory_comparison)
from scripts.analysis.utils.figure_data_utils import SIZE_ORDER, SPEED_ORDER, FRICTION_ORDER, FIG_SIZE, FIG2_ORDER, FIG3_ORDER, FIG4_ORDER
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# Panel plotters
# --------------------------------------------------
def plot_panel_c(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel c.
    """    
    plot_trajectory_comparison(
        df,
        colors=base_rs_palette[::-1],
        labels=["base", None, None],
        show_legend=False,
        xlabel="Screen X (Pixels)",
        ylabel="Screen Y (Pixels)",
        line_width=6,
        dash_pattern=[1,1.5],
        point_size=[300, 200],
        save_path=f"{output_path}/{figure_name}.svg",
    )
    

def plot_panel_d(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d.
    """
    fig, ax = plt.subplots(figsize=(3, 2.8))
    plot_rmse_trend(df, 
                    "Time_Num",
                    "RMSE",
                    "Task_Type",
                    palette=base_task12_palette,
                    xlabel="Timestep (a. u.)",
                    ax=ax,
                    yticks = [0, 30, 60],
                    show_legend=False,
                    line_width=2,
                    cap_size=0.3,
                    save_path=f"{output_path}/{figure_name}.svg"
                    )

def plot_panel_e1(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e1.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    plot_rate_point(
        df,
        x_col='source',
        y_col='catch',
        hue_col="source",
        plot_type="bar",
        xlabel="",
        ylabel="Success rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=["GCN RL", "H", "K"],
        xticklabels=["Full\nModel", "Monkey\nH", "Monkey\nK"],
        palette=base_monkey_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        bar_width=0.6,
        line_width=2,
        capsize=0.2,
    )

def plot_panel_e2(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel e2.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    plot_rate_point(
        df,
        x_col='source',
        y_col='catch',
        hue_col="source",
        plot_type="bar",
        xlabel="",
        ylabel="",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=["GCN RL", "H", "K"],
        xticklabels=["Full\nModel", "Monkey\nH", "Monkey\nK"],
        palette=base_monkey_palette, 
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        bar_width=0.6,
        line_width=2,
        capsize=0.2,
    )

def plot_panel_f(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel f.
    """
    plot_facet(df, 
               col_var="source",
               x_var="delta_v",
               y_var="catch_better",
               hue_var="source",
               ylabel="Rate of higher reward \n prey capture",
               palette_var=base_monkey_palette,
               height=3,
               aspect=1.6,
               plot_type="bar",
               save_path=f"{output_path}/{figure_name}.svg",
               width=0.5)


# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_figure1(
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
    set_plot_style(font_size=18)
    shared_data = load_shared_data(
        data_root="data",
        file_map={
            "trajectory": "examples/figure1_trajectory_data.parquet",
        },
    )
    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="figure1",
    )

    df_b = shared_data['trajectory']
    df_d = panel_data.get("figure1_d", pd.DataFrame())
    df_e1 = panel_data.get("figure1_e1", pd.DataFrame())
    df_e2 = panel_data.get("figure1_e2", pd.DataFrame())
    df_f = panel_data.get("figure1_f1", pd.DataFrame())
    
    plot_panel_c(df_b, output_path, 'figure1_c')
    plot_panel_d(df_d, output_path, 'figure1_d')
    plot_panel_e1(df_e1, output_path, 'figure1_e1')
    plot_panel_e2(df_e2, output_path, 'figure1_e2')
    plot_panel_f(df_f, output_path, 'figure1_f')

def run(data_root: str, output_path: str) -> None:
    plot_figure1(
        data_root=data_root,
        output_path=output_path,
    )
