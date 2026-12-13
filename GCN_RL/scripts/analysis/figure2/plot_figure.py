from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import load_figure_panel_data, load_shared_data
from scripts.analysis.utils.plot_utils import (set_plot_style, 
                                               plot_rate_point, 
                                               base_rs_palette, 
                                               plot_trajectory_comparison)
from scripts.analysis.utils.figure_data_utils import FIG_SIZE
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
    

FIG2_SWAP_ORDER = ["Base-model", "swap-model", "withoutGCN"]
base_rs_swap_palette = ['#93bad4', '#9DB8BB', '#e6ab02']

def plot_panel_d(df: pd.DataFrame, output_path: str, figure_name: str) -> None:
    """
    Plot panel d: edge-weight swap comparison on the predator task
    (No-RS / Swap-model / Full-model).
    """
    fig, ax = plt.subplots(figsize=(FIG_SIZE))
    plot_rate_point(
        df.sort_values(['agent_type'], ascending=[False]),
        x_col='agent_type',
        y_col='catch_pred',
        hue_col="agent_type",
        plot_type="bar",
        xlabel="",
        ylabel="Success Rate",
        yticks=[0.0, 0.5, 1.0],
        yticklabels=["0", ".5", "1"],
        xticks=[0, 1, 2],
        xticklabels=["No-RS\nModel", "Swap\nModel", "Full\nModel"],
        palette=base_rs_swap_palette,
        ax=ax,
        show_legend=False,
        save_path=f"{output_path}/{figure_name}.svg",
        left_set_bound=[0.0, 1.0],
        bottom_set_bound=[-0.5, 2.0],
        line_width=2,
        capsize=0.2,
        hue_order=FIG2_SWAP_ORDER,
    )

# --------------------------------------------------
# Figure builder
# --------------------------------------------------

def plot_figure2(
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
            "trajectory": "examples/figure2_trajectory_data.parquet",
        },
    )
    panel_data = load_figure_panel_data(
        data_root=data_root,
        figure_name="figure2",
    )
    df_b = shared_data['trajectory']
    df_d = panel_data.get("figure2_d", pd.DataFrame())

    plot_panel_b(df_b, output_path, 'figure2_b')    
    plot_panel_d(df_d, output_path, 'figure2_d')

def run(data_root: str, output_path: str) -> None:
    plot_figure2(
        data_root=data_root,
        output_path=output_path,
    )
