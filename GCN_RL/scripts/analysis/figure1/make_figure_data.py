"""
Build panel-ready datasets for Figure 1.

Unlike other figures that rely on precomputed summary datasets,
Figure 1 requires additional preprocessing of raw monkey behavioral data.
Monkey episodes are first classified and summarized at the episode level,
and then merged with agent evaluation summaries to construct
comparison-ready panel datasets.

The output is a dictionary of DataFrames, each corresponding to a panel.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd

from scripts.evaluation.pipeline.prediction.utils.monkey_sampling import load_monkey_pair, classify_monkey_episodes_by_task
from scripts.evaluation.pipeline.common.math_kinematics import reclassification_preys
from scripts.evaluation.pipeline.common.io_utils import load_shared_data, load_figure_condition_data
from scripts.analysis.utils.figure_data_utils import run_figure_data_pipeline

# --------------------------------------------------
# Episode-level monkey classification
# --------------------------------------------------

def classify_catch_value(data: np.ndarray, task_type: int) -> List[Any]:
    """
    Compute basic catch-related metrics for one monkey episode.

    Parameters
    ----------
    data : np.ndarray
        One monkey episode trajectory.
    task_type : int
        Task type:
        - 1: one-prey task
        - 2: two-prey task

    Returns
    -------
    list
        [
            catch_bool,
            catch_value,
            alternative_value,
            sub_value,
            catch_prey_idx,
            dist_ap1,
            dist_ap2,
            greatest_value,
        ]
    """
    agent = data[:, :2]
    prey1 = data[:, 2:4]
    prey2 = data[:, 4:6]

    prey1_value = data[0, 9]
    prey2_value = data[0, 10]

    catch_prey = 0
    catch_bool = True
    catch_value = 0.0
    alternative_value = 0.0
    sub_value = 0.0
    greatest_value = max(prey1_value, prey2_value)

    dist_ap1, dist_ap2 = reclassification_preys(agent, prey1, prey2)

    if task_type == 1:
        if dist_ap1 > 127:
            catch_bool = False
        else:
            catch_value = prey1_value
            catch_prey = 1

    elif task_type == 2:
        if dist_ap1 > 127 and dist_ap2 > 127:
            catch_bool = False
        else:
            if dist_ap1 < dist_ap2:
                catch_value = prey1_value
                alternative_value = prey2_value
                catch_prey = 1
            else:
                catch_value = prey2_value
                alternative_value = prey1_value
                catch_prey = 2

            sub_value = catch_value - alternative_value

    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    return [
        catch_bool,
        catch_value,
        alternative_value,
        sub_value,
        catch_prey,
        dist_ap1,
        dist_ap2,
        greatest_value,
    ]


def make_monkey_episode_dataframe(
    episodes: List[np.ndarray],
    task_type: int = 1,
) -> pd.DataFrame:
    """
    Convert monkey episodes into an episode-level summary dataframe.

    Parameters
    ----------
    episodes : list of np.ndarray
        List of monkey episode trajectories.
    task_type : int, optional
        Task type. Defaults to 1.

    Returns
    -------
    pd.DataFrame
        Episode-level dataframe with catch and distance metrics.
    """
    rows = []

    for episode in episodes:
        episode_length = len(episode)
        results = classify_catch_value(episode, task_type)
        rows.append([episode_length] + results)

    columns = [
        "length",
        "catch",
        "result_value",
        "opposite_value",
        "subtract_value",
        "catch_prey_idx",
        "dist_ap1",
        "dist_ap2",
        "greatest_value",
    ]
    return pd.DataFrame(rows, columns=columns)


def postprocess_monkey_dataframe(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Standardize monkey episode-level dataframe for downstream merging.

    Parameters
    ----------
    df : pd.DataFrame
        Monkey summary dataframe.
    source : str
        Monkey source label, e.g. "H" or "K".

    Returns
    -------
    pd.DataFrame
        Processed dataframe.
    """
    df = df.copy()
    df["source"] = source

    df["result_value"] = df["result_value"].astype(float)
    df["opposite_value"] = df["opposite_value"].astype(float)

    df["delta_v"] = np.abs(df["subtract_value"])
    df["catch_better"] = df["subtract_value"] >= 0

    return df


# --------------------------------------------------
# Monkey source data builder
# --------------------------------------------------

def build_monkey_task_dataframe(
    monkey_data_dir: str | Path,
    task_type: int,
) -> pd.DataFrame:
    """
    Build merged monkey dataframe for one task.

    Parameters
    ----------
    monkey_data_dir : str or Path
        Directory containing monkey .mat files.
    task_type : int
        Task type:
        - 1: prey10
        - 2: prey11

    Returns
    -------
    pd.DataFrame
        Merged monkey dataframe across H and K.
    """
    h_data, k_data = load_monkey_pair(monkey_data_dir)

    prey10_h, prey11_h, _ = classify_monkey_episodes_by_task(h_data)
    prey10_k, prey11_k, _ = classify_monkey_episodes_by_task(k_data)

    if task_type == 1:
        h_df = make_monkey_episode_dataframe(prey10_h, task_type=1)
        k_df = make_monkey_episode_dataframe(prey10_k, task_type=1)
    elif task_type == 2:
        h_df = make_monkey_episode_dataframe(prey11_h, task_type=2)
        k_df = make_monkey_episode_dataframe(prey11_k, task_type=2)
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    h_df = postprocess_monkey_dataframe(h_df, source="H")
    k_df = postprocess_monkey_dataframe(k_df, source="K")

    return pd.concat([h_df, k_df], ignore_index=True)


# --------------------------------------------------
# Agent source data loader
# --------------------------------------------------

def load_agent_task_dataframe(
    df: pd.DataFrame,
    condition_name: str,
    agent_type: str = "Base-model",
) -> pd.DataFrame:
    """
    Load agent test summary data for one condition.

    Parameters
    ----------
    df : pd.DataFrame
        Agent's figure data.
    condition_name : str
        Condition name to select, e.g. "prey1" or "prey2".
    agent_type : str, optional
        Agent type to select. Defaults to "Base-model".

    Returns
    -------
    pd.DataFrame
        Filtered agent dataframe.
    """ 

    task_df = df[
        (df["agent_type"] == agent_type) &
        (df["condition_name"] == condition_name)
    ].copy()

    return task_df


# --------------------------------------------------
# Merge monkey and agent data
# --------------------------------------------------

def build_task_comparison_dataframe(
    monkey_df: pd.DataFrame,
    agent_df: pd.DataFrame,
    *,
    rollout_label: str,
) -> pd.DataFrame:
    """
    Merge monkey and agent data into one comparison dataframe.

    Parameters
    ----------
    monkey_df : pd.DataFrame
        Processed monkey dataframe.
    agent_df : pd.DataFrame
        Filtered agent dataframe.
    rollout_label : str
        Original source label used by the agent dataframe.

    Returns
    -------
    pd.DataFrame
        Merged dataframe for figure-level analysis.
    """
    filtered_columns = [
        "length",
        "catch",
        "result_value",
        "source",
        "delta_v",
        "catch_better",
        "greatest_value",
    ]

    total_df = pd.concat(
        [agent_df[filtered_columns], monkey_df[filtered_columns]],
        ignore_index=True,
    )

    total_df["source"] = total_df["source"].replace(rollout_label, "GCN RL")
    total_df["group"] = np.where(
        total_df["source"] == "GCN RL",
        "GCNRL",
        "Monkeys",
    )
    return total_df


# --------------------------------------------------
# Figure-level builder
# --------------------------------------------------

def build_figure1_data(
    monkey_data_dir: str | Path,
    data_root: str | Path
) -> dict[str, pd.DataFrame]:
    """
    Build panel-ready datasets for Figure 1.

    Parameters
    ----------
    monkey_data_dir : str or Path
        Directory containing monkey .mat files.
    data_root : str or Path
        Root data directory, e.g. "data".

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary of Figure 1 panel dataframes.
    """
    shared_data = load_shared_data(
        data_root=data_root,
        file_map={
            "prediction": "prediction/prediction_metrics/all_prediction_metrics.parquet",
        },
    )

    figure_data = load_figure_condition_data(
        data_root=Path(data_root) / "generalization" / "figure_data",
        figure_name="figure2",
    )
    monkey_task1_df = build_monkey_task_dataframe(monkey_data_dir, task_type=1)
    monkey_task2_df = build_monkey_task_dataframe(monkey_data_dir, task_type=2)
    
    agent_task1_df = load_agent_task_dataframe(
        figure_data['figure2_number'],
        condition_name="prey1",
        agent_type="Base-model",
    )
    agent_task2_df = load_agent_task_dataframe(
        figure_data['figure2_number'],
        condition_name="prey2",
        agent_type="Base-model",
    )
    predict_df = shared_data['prediction']
    figure1_d = predict_df[(predict_df['Time_Num'] < 11) & 
                           (predict_df['agent'] == "Base-model")]

    figure1_e1 = build_task_comparison_dataframe(
        monkey_df=monkey_task1_df,
        agent_df=agent_task1_df,
        rollout_label="prey1_test_rollouts",
    )

    figure1_e2 = build_task_comparison_dataframe(
        monkey_df=monkey_task2_df,
        agent_df=agent_task2_df,
        rollout_label="prey2_test_rollouts",
    )
    figure1_f1 = figure1_e2[figure1_e2['delta_v'] != 0.0]
    figure1_f2 = agent_task2_df[agent_task2_df['delta_v'] != 0.0]
    output = {
        "figure1_d": figure1_d,
        "figure1_e1": figure1_e1,
        "figure1_e2": figure1_e2,
        "figure1_f1":figure1_f1, 
        "figure1_f2":figure1_f2, 
    }
    return output


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_figure1_data_pipeline(
    monkey_dir: str | Path,
    data_root: str ,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """
    Run the full Figure 1 data preparation pipeline.
    """

    return run_figure_data_pipeline(
        builder_fn=build_figure1_data,
        monkey_data_dir=monkey_dir,
        data_root=data_root,
        output_dir=output_dir
    )

def run(data_root: str, output_dir: str, monkey_dir: str) -> None:
    run_figure1_data_pipeline(
        data_root=data_root,
        output_dir=output_dir,
        monkey_dir=monkey_dir
    )
