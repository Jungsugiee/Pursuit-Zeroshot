from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from scripts.analysis.utils.seed_aggregation import aggregate_data_by_seed
from scripts.analysis.utils.figure_data_utils import run_figure_data_pipeline
from scripts.evaluation.pipeline.common.io_utils import load_figure_condition_data
# --------------------------------------------------
# Panel builders
# --------------------------------------------------

def make_panel_d_data(
    figure_name: str, 
    figure_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Build panel d data for Figure 2.
    """

    fig_df = figure_data[f"{figure_name}_predator"].copy()

    x_col = "agent_type"
    target_col = "catch_pred"
    seed_df = aggregate_data_by_seed(fig_df, [x_col, 'seed'], target_col)

    panel_df = seed_df.sort_values(['agent_type'], ascending=[False])
    return panel_df


# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure2_data(data_root: str | Path) -> dict[str, pd.DataFrame]:
    """
    Build panel-ready datasets for Figure 2.

    Parameters
    ----------
    data_root : str or Path
        Root data directory, e.g. "data".

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary with keys:

    """
    # Panel d shows the edge-weight swap comparison (No-RS / Swap-model /
    # Full-model) on the predator task, so its source is the swap
    # preprocessing pipeline (configs/preprocess/swap.yaml) rather than the
    # generalization pipeline's figure2_predator.parquet (which has only
    # two agent_type values and no longer feeds this panel).
    figure_data = load_figure_condition_data(
        data_root=Path(data_root) / "swap" / "figure_data_base",
        figure_name="figure2",
    )

    output = {
        "figure2_d": make_panel_d_data('figure2', figure_data),
    }
    return output


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure2_data_pipeline(
    data_root: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """
    Build and save Figure 2 panel-ready data.
    """
    return run_figure_data_pipeline(
        builder_fn=build_figure2_data,
        data_root=data_root,
        output_dir=output_dir,
    )

def run(data_root: str, output_dir: str) -> None:
    run_figure2_data_pipeline(
        data_root=data_root,
        output_dir=output_dir,
    )

