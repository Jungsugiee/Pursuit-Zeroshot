from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scripts.evaluation.pipeline.common.math_kinematics import cosine_similarity



# --------------------------------------------------
# 1. Load prediction rollout data
# --------------------------------------------------

def load_prediction_rollout(path: str | Path) -> pd.DataFrame:
    """
    Load one prediction rollout parquet file.

    Parameters
    ----------
    path : str or Path
        Path to one prediction rollout parquet file.

    Returns
    -------
    pd.DataFrame
        Prediction rollout dataframe.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prediction rollout file not found: {path}")
    return pd.read_parquet(path)


def load_model_prediction_rollouts(
    model_dir: str | Path,
    file_list: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load all prediction rollout files for one model.

    Parameters
    ----------
    model_dir : str or Path
        Directory containing model-specific prediction rollout parquet files.
    file_list : list of str, optional
        Explicit filenames to load. If None, all matching parquet files are loaded.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Mapping from condition name to rollout dataframe.
    """
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model prediction directory not found: {model_dir}")

    rollout_dict: Dict[str, pd.DataFrame] = {}

    if file_list is None:
        file_paths = sorted(model_dir.glob("*_prediction_rollout.parquet"))
    else:
        file_paths = [model_dir / file_name for file_name in file_list]

    for file_path in file_paths:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing prediction rollout file: {file_path}")

        condition_name = file_path.stem.replace("_prediction_rollout", "")
        rollout_dict[condition_name] = load_prediction_rollout(file_path)

    return rollout_dict


# --------------------------------------------------
# 2. Convert rollout dataframe to metric dataframe
# --------------------------------------------------

def build_prediction_metrics_df(pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute prediction metrics from a prediction rollout dataframe.

    For each row, this function compares predicted and actual agent coordinates
    and returns two rows:
    - one labeled 'Prediction'
    - one labeled 'Actual'

    Parameters
    ----------
    pred_df : pd.DataFrame
        Prediction rollout dataframe. Must contain:
        - source
        - time_num
        - pred_x, pred_y
        - actual_x, actual_y

    Returns
    -------
    pd.DataFrame
        Metric dataframe with columns:
        [Source, Time, Time_Num, Type, Distance, CosSim, SE, MSE, RMSE, X, Y]
    """
    required_cols = {
        "source",
        "time_num",
        "pred_x",
        "pred_y",
        "actual_x",
        "actual_y",
    }
    missing = required_cols - set(pred_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in prediction dataframe: {missing}")

    result_rows = []

    for _, row in pred_df.iterrows():
        source = row["source"]
        time_num = int(row["time_num"])
        time_str = f"t+{time_num}"

        prediction = np.array([row["pred_x"], row["pred_y"]], dtype=float)
        actual = np.array([row["actual_x"], row["actual_y"]], dtype=float)

        dist_between = float(np.linalg.norm(actual - prediction))
        cosim_between = cosine_similarity(actual, prediction)
        se = np.square(actual - prediction).tolist()
        mse = float(np.mean((actual - prediction) ** 2))
        rmse = float(np.sqrt(mse))

        result_rows.append(
            [
                source,
                time_str,
                time_num,
                "Prediction",
                dist_between,
                cosim_between,
                se,
                mse,
                rmse,
                float(prediction[0]),
                float(prediction[1]),
            ]
        )

        result_rows.append(
            [
                source,
                time_str,
                time_num,
                "Actual",
                dist_between,
                cosim_between,
                se,
                mse,
                rmse,
                float(actual[0]),
                float(actual[1]),
            ]
        )

    columns = [
        "Source",
        "Time",
        "Time_Num",
        "Type",
        "Distance",
        "CosSim",
        "SE",
        "MSE",
        "RMSE",
        "X",
        "Y",
    ]
    return pd.DataFrame(result_rows, columns=columns)


# --------------------------------------------------
# 3. Process one model
# --------------------------------------------------

def process_one_model_predictions(
    model_dir: str | Path,
    agent_name: str,
    file_list: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Load all prediction rollout files for one model and compute prediction metrics.

    Parameters
    ----------
    model_dir : str or Path
        Directory containing prediction rollout parquet files for one model.
    agent_name : str
        Name used to label the model in the final dataframe.
    file_list : list of str, optional
        Explicit files to load.

    Returns
    -------
    pd.DataFrame
        Combined metric dataframe for the model.
    """
    rollout_dict = load_model_prediction_rollouts(model_dir, file_list=file_list)

    per_condition_dfs = []

    for condition_name, pred_df in rollout_dict.items():
        metric_df = build_prediction_metrics_df(pred_df)

        # Keep only prediction rows for downstream evaluation,
        # matching the original analysis behavior.
        metric_df = metric_df[metric_df["Type"] == "Prediction"].copy()

        metric_df["agent"] = agent_name
        metric_df["condition_name"] = condition_name

        if "prey1" in condition_name:
            metric_df["Task_Type"] = "task 1"
        elif "prey2" in condition_name:
            metric_df["Task_Type"] = "task 2"
        else:
            metric_df["Task_Type"] = condition_name

        per_condition_dfs.append(metric_df)

    if not per_condition_dfs:
        return pd.DataFrame()

    return pd.concat(per_condition_dfs, ignore_index=True)


# --------------------------------------------------
# 4. Process all models
# --------------------------------------------------

def process_all_predictions(
    prediction_root: str | Path,
    model_mapping: Dict[str, str],
    agent_rename_map: Optional[Dict[str, str]] = None,
    file_list: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Process prediction rollout outputs for all models and combine them into one
    analysis dataframe.

    Parameters
    ----------
    prediction_root : str or Path
        Root directory containing model subdirectories.
    model_mapping : Dict[str, str]
        Mapping from model directory name to analysis label.
        Example:
            {
                "Base-model": "model-p1",
                "withoutGCN": "woGCN-p2",
            }
    agent_rename_map : Dict[str, str], optional
        Mapping used to rename analysis labels in the final dataframe.
    file_list : list of str, optional
        Explicit filenames to load for each model.

    Returns
    -------
    pd.DataFrame
        Combined prediction metric dataframe across all models.
    """
    prediction_root = Path(prediction_root)
    if not prediction_root.exists():
        raise FileNotFoundError(f"Prediction root directory not found: {prediction_root}")

    all_model_dfs = []

    for model_dir_name, agent_name in model_mapping.items():
        model_dir = prediction_root / model_dir_name
        model_df = process_one_model_predictions(
            model_dir=model_dir,
            agent_name=agent_name,
            file_list=file_list,
        )

        if not model_df.empty:
            all_model_dfs.append(model_df)

    if not all_model_dfs:
        return pd.DataFrame()

    total_prediction = pd.concat(all_model_dfs, ignore_index=True)
    total_prediction["Time_Num"] = total_prediction["Time_Num"].astype(int)

    if agent_rename_map is not None:
        total_prediction["agent"] = total_prediction["agent"].map(agent_rename_map)

    return total_prediction