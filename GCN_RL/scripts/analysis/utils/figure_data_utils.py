from pathlib import Path
from typing import Callable

import pandas as pd
from scripts.evaluation.pipeline.common.io_utils import save_panel_data_dict

FIG2_ORDER = ['withoutGCN', 'Base-model']
FIG3_ORDER = ['high', 'medium', 'Base-model']
FIG4_ORDER = ['withoutAffd', 'Base-model']
SIZE_ORDER = ["1280X720", "1920X1080", "2560X1440"]
SPEED_ORDER = ['4-8', '7-11', '10-14']
FRICTION_ORDER =['$\\mu$ - 0.1', '$\\mu$', '$\\mu$ + 0.1']
FIG_SIZE = [3.2, 4]

def run_figure_data_pipeline(
    builder_fn: Callable[[str | Path], dict[str, pd.DataFrame]],
    output_dir: str | Path,
    **builder_kwargs,
) -> dict[str, pd.DataFrame]:
    """
    Build and save panel-ready data for one figure.

    Parameters
    ----------
    builder_fn : callable
        Function that builds a dict of panel dataframes.
    output_dir : str or Path
        Directory where panel-ready data will be saved.
    **builder_kwargs : dict
        Additional keyword arguments passed to `builder_fn`. These typically
        include paths to input data 

    Returns
    -------
    dict[str, pd.DataFrame]
        Built panel data dictionary.
    """
    panel_data_dict = builder_fn(**builder_kwargs)
    save_panel_data_dict(panel_data_dict, output_dir=output_dir)
    return panel_data_dict