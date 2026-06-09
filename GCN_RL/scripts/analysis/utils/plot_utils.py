
import pandas as pd
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns 
import numpy as np
from typing import List, Union, Optional, Any, Tuple, Literal

from scripts.analysis.utils.seed_aggregation import bootstrap_mean_ci
from scripts.analysis.utils.stats_utils import gee_fit, gee_predict_ci

base_task12_palette = ['#9B8EC7', '#93bad4']
base_monkey_palette = ['#93bad4', '#668eaa','#003f5c']
base_parallel_palette = ['#9ad9bf',  '#51b28e', '#93bad4'] 
base_rs_palette = ['#e6ab02', '#93bad4']
base_woaff_palette = ['#e7298a', '#93bad4']

def set_plot_style(font_size: int = 21):
    """
    Sets Matplotlib parameters to match Nature journal standards.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        'font.size': font_size,
        "axes.spines.top": False,
        "axes.spines.right": False,
        'axes.linewidth': 1.0,
        'axes.titlesize': font_size + 2,
        'axes.labelsize': font_size,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'legend.fontsize': font_size,
        'legend.frameon': False,  # Remove legend box
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'figure.dpi': 300, 
        "savefig.dpi": 600,
    })


def plot_trajectory_comparison(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    colors: List[str] = ['#E63946', '#457B9D', '#2A9D8F'], 
    labels: List[str] = ['Low path', 'Medium path', 'High path'],
    screen_size: Tuple[int, int] = (1920, 1080),
    save_path: Optional[str] = None,          
    xlabel: Optional[str] = "", 
    ylabel: Optional[str] = "",
    show_legend: bool = True,
    line_width: float = 2.5,
    dash_pattern: Tuple[float, float] = (5, 5),
    point_size: Tuple[float, float] = [100, 60]
) -> plt.Axes:
    """
    Plots the trajectories of the subject, prey, and models.
        
    Returns:
        plt.Axes: The axes object with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    lbl_1 = labels[0] if show_legend else None
    lbl_2 = labels[1] if show_legend else None
    lbl_3 = labels[2] if show_legend else None
    lbl_subj = "Subject path" if show_legend else None
    lbl_prey = "Prey path" if show_legend else None
            
    # 1. Plot Trajectories
    # Main Model
    ax.plot(df['pred_x'], df['pred_y'], color=colors[0], label=lbl_1, linewidth=line_width*1.2, alpha=0.8, solid_capstyle='round')
    
    # Compared Model 1
    ax.plot(df['compared_pred_x'], df['compared_pred_y'], color=colors[1], label=lbl_2, linewidth=line_width, alpha=0.8, solid_capstyle='round')
    
    # Compared Model 2 (Only if data exists/not NaN)
    if not df['compared_pred2_x'].isna().all():
        ax.plot(df['compared_pred2_x'], df['compared_pred2_y'], color=colors[2], label=lbl_3, linewidth=line_width, solid_capstyle='round')
        
    # Ground Truth (Subject & Prey)
    ax.plot(df['actual_x'], df['actual_y'], color='grey', label=lbl_subj, linewidth=line_width, alpha=0.8, solid_capstyle='round')
    ax.plot(df['prey_x'], df['prey_y'], color='grey', dashes=dash_pattern, label=lbl_prey, linewidth=line_width*0.8, alpha=0.8, dash_capstyle='round')

    # 2. Plot Start Points
    ax.scatter(df['pred_x'].iloc[0], df['pred_y'].iloc[0], s=point_size[0], marker="*", color='k', zorder=10)
    ax.scatter(df['prey_x'].iloc[0], df['prey_y'].iloc[0], s=point_size[1], marker='x', color='k', zorder=10, linewidths=5)

    # 3. Styling & Limits
    width, height = screen_size
    ax.set_ylim([0, height])
    ax.set_xlim([0, width])
    
    # Custom Ticks (As per original code)
    ax.set_yticks([height/2, height])
    ax.set_xticks([0, width/2, width])
    
    for spine in ax.spines.values():
        spine.set_color('grey')
        

    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='upper right', frameon=False) # Frameon False for cleaner look
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(save_path, bbox_inches='tight', format="svg")
    return ax


def plot_rmse_trend(
    df: pd.DataFrame,
    x_col: str = "Time_Num",
    y_col: str = "RMSE",
    hue_col: str = "agent",
    palette: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
    xlabel: str = "Timestep",
    ylabel: str = "RMSE(pixel)",
    yticks: Optional[List[float]] = None,
    baseline_y: float = 30.0,
    show_legend: bool = True,
    font_size: int = 18,
    line_width: float = 2.5, 
    marker: Optional[str] = None,
    cap_size: float=0.1
) -> plt.Axes:
    """
    Plots the RMSE trend over time using a pointplot with error bars.
        
    Returns:
        plt.Axes: The plot axes.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))

    # Sort data by agent for consistent plotting order (Optional)
    if hue_col in df.columns:
        df = df.sort_values(hue_col, ascending=False)

    # Plot using Seaborn Pointplot
    sns.pointplot(
        data=df, 
        x=x_col, 
        y=y_col, 
        hue=hue_col, 
        palette=palette, 
        errorbar='se', 
        err_kws={'linewidth': line_width}, # Replaces 'errwidth' for newer seaborn versions
        ax=ax,
        markers=marker,
        capsize=cap_size
    )

    # Draw Baseline
    ax.axhline(baseline_y, color='grey', linestyle='--')

    # Axis Labels
    ax.set_xlabel(xlabel, fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)
    
    # Tick Settings
    ax.tick_params(axis='both', which='major', labelsize=font_size, direction='in')
    
    if yticks:
        ax.set_yticks(yticks)
        ax.set_ylim([min(yticks), max(yticks)]) 

    # Despine (Remove top and right borders)
    sns.despine(ax=ax, offset=5, trim=True)

    # Legend Handling
    if show_legend:
        # Create legend with specific font size
        ax.legend(frameon=False, fontsize=font_size)
    else:
        # Remove legend if exists
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    # Save Handling
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        ax.figure.savefig(save_path, format="svg", bbox_inches='tight')

    return ax

def plot_facet(
    data: pd.DataFrame, 
    col_var: str, 
    x_var: str, 
    palette_var: Union[str, List[float]],
    plot_type: str = 'violin',
    y_var: Optional[str] = None,
    hue_var: Optional[str] = None,
    target_value: Optional[Union[str, int, float]] = None, 
    ylabel: Optional[str] = None,
    xticks: Optional[List[float]] = None,
    xticklabels: Optional[List[float]] = None,
    yticks: Optional[List[float]] = None,
    yticklabels: Optional[List[float]] = None,
    ylim: Optional[List[float]] = None,
    height: float = 3.0,
    aspect: float = 1.5,
    alpha: float = 0.6,
    save_path: Optional[str] = None, 
    font_size: int = 18, 
    show_legend: bool = False, 
    join: bool = False,       
    capsize: float = 0.1,     
    scale: float = 1.0,
    left_set_bound: Optional[List[float]] = None,
    bottom_set_bound: Optional[List[float]] = None,
    width: float = 0.2       
) -> sns.FacetGrid:
    """
    Generates a FacetGrid violin plot styled for academic papers.
    Optionally filters data to plot only a specific target value.

    Returns:
    --------
    sns.FacetGrid
        The created FacetGrid object for further customization.
    """
    
    plot_data = data.copy()
    if target_value is not None:
        plot_data = plot_data[plot_data[col_var] == target_value]
        
    g = sns.FacetGrid(
        plot_data.sort_values(col_var), 
        col=col_var, 
        hue=hue_var, 
        height=height,
        aspect=aspect,
        palette=palette_var
    )

    if plot_type == 'violin':
        g.map(
            sns.violinplot, 
            x_var, 
            y_var, 
            alpha=alpha, 
            density_norm='width',
            linewidth=width
        )
        
    elif plot_type == 'point':
        g.map(
            sns.pointplot, 
            x_var, 
            y_var, 
            errorbar='se',         
            scale=scale,           
            join=join,             
            capsize=capsize,       
            err_kws={'linewidth':width}
        )
    
    elif plot_type == 'bar':
        g.map(
            sns.barplot, 
            x_var, 
            y_var,
            width=width
        )

    g.set_xlabels("")
    g.set_ylabels("")
    if ylabel:
        g.set_ylabels(ylabel, fontsize=font_size)
    g.set_titles("{col_name}")
    
    if ylim is not None: 
        g.set(ylim=ylim)

    for ax in g.axes.flat:
        ax.set_title(ax.get_title(), fontsize=font_size)
            # --- Axis Formatting ---
        if xticks is not None and xticklabels is not None:
            ax.set_xticks(xticks)
            ax.set_xticklabels(xticklabels)
        if bottom_set_bound is not None: 
            ax.spines['bottom'].set_bounds(bottom_set_bound[0], bottom_set_bound[1])
        if yticks is not None and yticklabels is not None:
            ax.set_yticks(yticks)
            ax.set_yticklabels(yticklabels)
        if left_set_bound is not None: 
            ax.spines['left'].set_bounds(left_set_bound[0], left_set_bound[1])
        ax.tick_params(axis='both', labelsize=font_size)

    if show_legend and (hue_var is not None):
        g.add_legend()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, format="svg", bbox_inches='tight')
    
    return g

def plot_violin(
    df: pd.DataFrame, 
    x_col: str, 
    y_col: Optional[str] = None,
    hue_col: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    color: Union[str, List[float]]=None, 
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    save_path: Optional[str] = None, 
    xticks: Optional[List[float]] = None,
    xticklabels: Optional[List[float]] = None,
    yticks: Optional[List[float]] = None,
    yticklabels: Optional[List[float]] = None,
    alpha: float = 0.6,
    font_size: int = 18,
) -> plt.Axes:
    """
    Generates a single violin plot without FacetGrid.

    Returns:
    --------
    plt.Axes
        The matplotlib axes object containing the plot.
    """
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))
        
    sns.violinplot(
        data=df, 
        x=x_col, 
        y=y_col,
        hue=hue_col,
        ax=ax, 
        color=color, 
        alpha=alpha, 
    )
    
    ax.set_xlabel(xlabel, fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)

    sns.despine(ax=ax, trim=True)
    
    if xticks is not None and xticklabels is not None:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
        
    if yticks is not None and yticklabels is not None:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)
    
    # Save Handling
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(save_path, format="svg", bbox_inches='tight')
    
    return ax


def plot_cosine_similarity(
    cos_df: pd.DataFrame,
    value_col: str = "cos_sim",
    title: str | None = None,
    ylabel: str = "Cosine similarity",
    xlabel: str | None = None,
    ci: float = 95.0,
    n_boot: int = 10000,
    rng_seed: int = 0,
    add_zero_line: bool = False,
    show_points: bool = True,
    point_size: float = 3.0,
    violin_width: float = 0.85,
    fig_width: float | None = None,
    fig_height: float = 2.8,
    save_path: str | None = None,
):
    # Basic validation
    if value_col not in cos_df.columns:
        raise ValueError(f"cos_df must contain '{value_col}'")

    df = cos_df.copy()
    df = df[np.isfinite(df[value_col].values)]

    # Choose figure width automatically for grouped plots
    if fig_width is None:
        fig_width = 2.5

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Violin (single)
    sns.violinplot(
        data=df,
        y=value_col,
        inner=None,
        cut=0,
        linewidth=0.9,
        width=violin_width,
        color="white",
        palette=["#EAEAEA"],
        ax=ax,
    )

    # Points (seeds)
    if show_points:
        sns.stripplot(
            data=df,
            y=value_col,
            jitter=0.1,
            size=point_size,
            alpha=0.9,
            ax=ax,
        )

    # Mean ± bootstrap CI
    x = df[value_col].to_numpy()
    mean = float(np.mean(x)) if len(x) else np.nan
    lo, hi = bootstrap_mean_ci(x, n_boot=n_boot, ci=ci, seed=rng_seed)
    ax.errorbar(
        x=0,
        y=mean,
        yerr=[[mean - lo], [hi - mean]],
        fmt="o",
        markersize=2,
        capsize=3,
        elinewidth=1.0,
        color="black",
        zorder=10,
    )

    # Axis cosmetics
    ax.set_xticks([0])
    ax.set_xlabel(xlabel if xlabel is not None else "")

    if add_zero_line:
        ax.axhline(0, linewidth=0.8, color="black", alpha=0.55)

    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    sns.despine(ax=ax, trim=True)
    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, format="svg", bbox_inches="tight")

    return fig, ax

def plot_affordance_heatmap(
    heatmap_data: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    cmap: str = 'viridis',
    xlabel: str = 'Delta distance of preys',
    ylabel: str = 'Delta values of preys',
    xticks: Optional[List[float]] = None,
    xticklabels: Optional[List[float]] = None,
    yticks: Optional[List[float]] = None,
    yticklabels: Optional[List[float]] = None,
    reverse_y: bool = True,
    show_cbar: bool = False,
    save_path: Optional[str] = None
) -> plt.Axes:
    """
    Plots a heatmap with custom ticks and labels suitable for Nature journals.
    
    Returns:
        plt.Axes: The plot axes.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
        
    # Prepare data for plotting
    # If reverse_y is True, we flip the dataframe upside down.
    # This is common to make the Y-axis look like a graph (0 at bottom) instead of a matrix (0 at top).
    data_to_plot = heatmap_data.iloc[::-1] if reverse_y else heatmap_data
    
    # Draw Heatmap
    sns.heatmap(
        data_to_plot, 
        annot=False, 
        cmap=cmap, 
        linewidths=0,
        cbar=show_cbar,
        ax=ax,
        vmin=0,
        vmax=1
    ) 

    # --- Axis Formatting ---
    if xticks is not None and xticklabels is not None:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
        
    if yticks is not None and yticklabels is not None:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)

    # Set Labels
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Clean styling (Optional: Remove ticks if not needed)
    ax.tick_params(axis='both', which='both', length=0) # Remove tick marks for cleaner look

    # --- Save Handling ---
    if save_path:
        # bbox_inches='tight' ensures labels are not cut off
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(save_path, format="svg", bbox_inches='tight')

    return ax

def plot_rate_point(
    df: pd.DataFrame,
    x_col: str = "sizes",
    y_col: str = "catch",
    hue_col: str = "agent_type",
    plot_type: str = "point",
    palette: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
    xlabel: str = "Size of Environment",
    ylabel: str = "Success Rate",
    xticks: Optional[List[float]] = None,
    xticklabels: Optional[List[float]] = None,
    yticks: Optional[List[float]] = None,
    yticklabels: Optional[List[float]] = None,
    ylim: Tuple[float, float] = (0.0, 1.05),
    font_size: int = 18,
    show_legend: bool = True, 
    left_set_bound: Optional[List[float]] = None,
    bottom_set_bound: Optional[List[float]] = None,
    hue_order: List[str] = None,
    value_order: List[str] = None, 
    bar_width: Optional[float] = 0.8,
    line_width: float = 2.5, 
    capsize=0.1,
    marker: Optional[str] = None
) -> plt.Axes:
    """
    Plots the Success Rate vs Environment Size using a pointplot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))
        
    if plot_type == "point":
        sns.pointplot(
            data=df, 
            x=x_col, 
            y=y_col, 
            hue=hue_col, 
            palette=palette, 
            errorbar='se', 
            err_kws={'linewidth': line_width}, 
            capsize=capsize,               
            ax=ax,
            markers=marker,
            order=value_order,
            hue_order=hue_order
        )
    elif plot_type == "bar":
        sns.barplot(
            data=df, 
            x=x_col, 
            y=y_col, 
            hue=hue_col,
            palette=palette,
            width=bar_width,
            err_kws={'linewidth': line_width},
            order=value_order,
            hue_order=hue_order
        )
    # Axis Labels
    ax.set_xlabel(xlabel, fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)
    
    if xticks is not None and xticklabels is not None:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
        
    if yticks is not None and yticklabels is not None:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)

    ax.tick_params(axis='both', labelsize=font_size)
    
    if ylim:
        ax.set_ylim(ylim)

    if left_set_bound is not None:
        ax.spines['left'].set_bounds(left_set_bound[0], left_set_bound[1])
    if bottom_set_bound is not None:
        ax.spines['bottom'].set_bounds(bottom_set_bound[0], bottom_set_bound[1])

    if show_legend:
        ax.legend(frameon=False, fontsize=font_size)
    else:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    # Save Handling
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(save_path, format="svg", bbox_inches='tight')

    return ax

# -----------------------------
# Plot helper that matches your plotting style
# -----------------------------
def plot_rate_point_with_gee(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hue_col: str = "agent_type",
    plot_type: str = "point",
    palette: Optional[List[str]] = None,

    # GEE settings
    gee_formula: Optional[str] = None,
    gee_family: Literal["binomial", "poisson"] = "binomial",
    group_col: str = "session_id",

    # prediction grid controls
    pred_x_col: Optional[str] = None,  
    pred_x_values: Optional[np.ndarray] = None,
    fixed_vals: Optional[dict] = None, 
    show_pred_by_hue: bool = True,     

    # plotting style
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
    xlabel: str = "",
    ylabel: str = "",
    xticks: Optional[List[float]] = None,
    xticklabels: Optional[List[str]] = None,
    yticks: Optional[List[float]] = None,
    yticklabels: Optional[List[str]] = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Tuple[float, float] = (0.0, 1.05),
    font_size: int = 18,
    show_legend: bool = True,
    left_set_bound: Optional[List[float]] = None,
    bottom_set_bound: Optional[List[float]] = None,
    line_width: float = 2.5,
    ci_alpha: float = 0.20,
    hue_order: Optional[List[str]] = None,
) -> plt.Axes:
    """
    Plot raw point/bar + GEE prediction line and 95% CI band.
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 3))

    # ---- hue order & color mapping ----
    if show_pred_by_hue and hue_col in df.columns:
        if hue_order is not None:
            hue_levels = hue_order
        else:
            hue_levels = pd.Categorical(df[hue_col]).categories.tolist()

        if palette is not None:
            color_map = {h: palette[i] for i, h in enumerate(hue_levels)}
        else:
            color_map = {h: None for h in hue_levels}
    else:
        hue_levels = [None]
        color_map = {None: None}

    # ---- GEE prediction overlay ----
    if gee_formula is not None:
        res = gee_fit(df=df, formula=gee_formula, group_col=group_col, family=gee_family)

        if pred_x_col is None:
            pred_x_col = x_col

        if pred_x_values is None:
            if pd.api.types.is_numeric_dtype(df[pred_x_col]):
                pred_x_values = np.sort(df[pred_x_col].unique())
            else:
                pred_x_values = df[pred_x_col].astype("category").cat.categories.to_list()

        if fixed_vals is None:
            fixed_vals = {}

        # build prediction grid
        rows = []
        for h in hue_levels:
            for xv in pred_x_values:
                row = {pred_x_col: xv}
                if h is not None:
                    row[hue_col] = h
                for k, v in fixed_vals.items():
                    row[k] = v
                rows.append(row)

        pred_df = pd.DataFrame(rows)
        pred_df_ci = gee_predict_ci(res, pred_df)

        # draw lines + CI
        if show_pred_by_hue and hue_col in pred_df_ci.columns:
            for h in hue_levels:
                dsub = pred_df_ci[pred_df_ci[hue_col] == h]

                if len(dsub) == 0:
                    continue

                if pd.api.types.is_numeric_dtype(dsub[pred_x_col]):
                    dsub = dsub.sort_values(pred_x_col)

                ax.plot(
                    dsub[pred_x_col],
                    dsub["pred"],
                    linewidth=line_width,
                    color=color_map[h],
                )
                ax.fill_between(
                    dsub[pred_x_col],
                    dsub["lo"],
                    dsub["hi"],
                    alpha=ci_alpha,
                    color=color_map[h],
                )
        else:
            dsub = pred_df_ci.copy()
            if pd.api.types.is_numeric_dtype(dsub[pred_x_col]):
                dsub = dsub.sort_values(pred_x_col)

            ax.plot(dsub[pred_x_col], dsub["pred"], linewidth=line_width)
            ax.fill_between(dsub[pred_x_col], dsub["lo"], dsub["hi"], alpha=ci_alpha)

    # ---- Axis labels & formatting ----
    ax.set_xlabel(xlabel, fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)

    if xticks is not None and xticklabels is not None:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)

    if yticks is not None and yticklabels is not None:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)

    ax.tick_params(axis='both', labelsize=font_size)
    
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)

    if left_set_bound is not None:
        ax.spines['left'].set_bounds(left_set_bound[0], left_set_bound[1])
    if bottom_set_bound is not None:
        ax.spines['bottom'].set_bounds(bottom_set_bound[0], bottom_set_bound[1])

    if show_legend:
        ax.legend(frameon=False, fontsize=font_size)
    else:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    if save_path:
        ax.figure.savefig(save_path, format="svg", bbox_inches='tight')

    return ax