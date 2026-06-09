
import numpy as np
import pandas as pd
import re
from typing import List, Union, Optional, Any, Tuple, Sequence, Callable, Dict

def extract_episode_data(
    data: List[Any], 
    compared_data: List[Any], 
    compared_data2: Optional[List[Any]] = None, 
    episode_idx: int = 0, 
    time_steps: int = 29
) -> pd.DataFrame:
    """
    Extracts and formats trajectory data for a specific episode.

    Returns:
        pd.DataFrame: Formatted dataframe containing coordinates for the episode.
    """
    start_idx = episode_idx * time_steps
    end_idx = start_idx + time_steps
    
    # Slicing the episode
    episode = data[start_idx:end_idx]
    episode_comp1 = compared_data[start_idx:end_idx]
    episode_comp2 = compared_data2[start_idx:end_idx] if compared_data2 is not None else [None]*time_steps

    traj_list = []
    
    for i in range(len(episode)):
        # Data parsing logic (Keeping original indexing logic)
        curr = episode[i]
        comp1 = episode_comp1[i]
        comp2 = episode_comp2[i]
        
        # Extract features (Ensure indices align with your data structure)
        # Note: Added safety check for compared_data2 if it is None
        comp2_features = comp2[2][:2] if comp2 is not None else [np.nan, np.nan]

        # Flatten features
        features = [
            np.array(curr[1]).ravel(),      # step info
            np.array(curr[2][:2]).ravel(),  # pred_x, pred_y
            np.array(curr[2][2:4]).ravel(), # prey_pred_x, prey_pred_y
            np.array(curr[3][:2]).ravel(),  # actual_x, actual_y
            np.array(curr[3][2:4]).ravel(), # prey_y, prey_x (Original order preserved)
            np.array(comp1[2][:2]).ravel(), # compared_pred_x, y
            np.array(comp2_features).ravel() # compared_pred2_x, y
        ]
        
        row_data = np.concatenate(features)
        traj_list.append(row_data)

    columns = [
        'step', 'pred_x', 'pred_y', 'prey_pred_x', 'prey_pred_y',
        'actual_x', 'actual_y', 'prey_y', 'prey_x',
        'compared_pred_x', 'compared_pred_y', 
        'compared_pred2_x', 'compared_pred2_y'
    ]
    if not traj_list: # 리스트가 비어있을 경우 예외 처리
        return pd.DataFrame(columns=columns, dtype=float)

    np_traj = np.array(traj_list, dtype=np.float64) 

    return pd.DataFrame(np_traj, columns=columns)


def make_affordance_matrix(
    df: pd.DataFrame,
    index_col: str,
    col_col: str,
    value_col: str,
    all_index: Sequence,
    all_cols: Sequence,
    aggfunc: str | Callable = "mean",
    fill_value: float = 0.0,
) -> np.ndarray:
    """
    Build an affordance matrix using a pivot_table and enforce a fixed shape
    via reindexing on (all_index, all_cols).

    Returns - mat : np.ndarray of shape (len(all_index), len(all_cols))
    """
    mat = df.pivot_table(
        index=index_col,
        columns=col_col,
        values=value_col,
        aggfunc=aggfunc,
        dropna=False,
    )
    mat = mat.reindex(index=all_index, columns=all_cols).fillna(fill_value)
    return mat.to_numpy()

def build_seed_matrices(
    full_df: pd.DataFrame,
    seed_col: str,
    seeds: Sequence,
    index_col: str,
    col_col: str,
    value_col: str,
    all_index: Sequence,
    all_cols: Sequence,
    aggfunc: str | Callable = "mean",
    fill_value: float = 0.0,
) -> Dict:
    """
    Compute affordance matrix per seed.

    Returns - seed_to_mat : dict[seed, np.ndarray]
    """
    seed_to_mat: Dict = {}
    for s in seeds:
        df_s = full_df[full_df[seed_col] == s]
        seed_to_mat[s] = make_affordance_matrix(
            df_s,
            index_col=index_col,
            col_col=col_col,
            value_col=value_col,
            all_index=all_index,
            all_cols=all_cols,
            aggfunc=aggfunc,
            fill_value=fill_value,
        )
    return seed_to_mat

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray, eps: float = 1e-12) -> float:
    """
    Cosine similarity between two 1D vectors.
    """
    a = np.asarray(vec_a, dtype=float).ravel()
    b = np.asarray(vec_b, dtype=float).ravel()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
    return float(np.dot(a, b) / denom)


def cosine_similarities_to_reference(
    ref_vec: np.ndarray,
    seed_to_mat: Dict,
) -> pd.DataFrame:
    """
    Compute cosine similarity between a fixed reference vector and each seed matrix.

    Returns
    -------
    df_cos : DataFrame with columns ['seed', 'cos_sim']
    """
    ref = np.asarray(ref_vec, dtype=float).ravel()
    rows = []
    for seed, mat in seed_to_mat.items():
        cos = cosine_similarity(ref, mat.ravel())
        rows.append({"seed": seed, "cos_sim": cos})
    return pd.DataFrame(rows)

def bootstrap_mean_ci(
    x: Sequence[float],
    n_boot: int = 10000,
    ci: float = 95.0,
    seed: int = 0,
) -> Tuple[float, float]:
    """
    Percentile bootstrap CI for the mean.
    Resamples x with replacement (size = len(x)) n_boot times.

    Returns
    -------
    (lo, hi)
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (np.nan, np.nan)

    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, n), replace=True).mean(axis=1)

    alpha = (100.0 - ci) / 2.0
    lo, hi = np.percentile(boots, [alpha, 100.0 - alpha])
    return (float(lo), float(hi))


def sort_interval_strings(interval_strings: pd.Series) -> list[str]:
    def left_edge(s: str) -> float:
        m = re.match(r"[\(\[]\s*([^,]+),", str(s))
        return float(m.group(1)) if m else float("inf")

    unique_bins = interval_strings.dropna().unique().tolist()
    return sorted(unique_bins, key=left_edge)

def calculate_heatmap_matrix(
    df: pd.DataFrame, 
    index_col: str = "scaled_delta_value", 
    columns_col: str = "delta_dist_bin", 
    values_col: str = "affordance",
    aggfunc: str = "mean"
) -> pd.DataFrame:
    """
    Creates a pivot table for heatmap visualization.
    
    Returns:
        pd.DataFrame: A pivoted dataframe (matrix).
    """
    
    bin_order = sort_interval_strings(df[columns_col])

    df[columns_col] = pd.Categorical(
        df[columns_col],
        categories=bin_order,
        ordered=True,
    )

    # Create pivot table
    heatmap_data = df.pivot_table(
        index=index_col, 
        columns=columns_col, 
        values=values_col, 
        aggfunc=aggfunc
    )
    
    return heatmap_data

def aggregate_data_by_seed(
    df: pd.DataFrame, 
    group_cols: List[str] = ['sizes', 'agent_type', 'sample'], 
    target_col: str = "catch"
) -> pd.DataFrame:
    """
    Aggregates raw data into seed-level averages.
    Useful for creating the input dataframe for plotting.

    Returns: 
        pd.DataFrame: A pivoted dataframe.
    """
    # Calculate mean per sample (seed)
    seed_df = df.groupby(group_cols)[target_col].mean().reset_index()
    
    return seed_df

def aggregate_catch_better(
    df: pd.DataFrame,
    x_col: str,
    target_col: str,
    group_cols: List[str],
    filter_value: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Aggregate catch-better trials at the seed level.

        Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing trial- or episode-level results.
    x_col : str
        Column used as the main x-axis grouping variable.
    target_col : str
        Target metric to aggregate.
    group_cols : list of str
        Grouping columns passed to `aggregate_data_by_seed`.
    filter_value : str, optional
        Specific value in `x_col` used to create a filtered seed-level
        dataframe. If None, no filtered dataframe is produced.

    Returns
    -------
    Tuple[pd.DataFrame, Optional[pd.DataFrame]]
    """
    df = df.copy()

    # Select valid catch-better trials
    caught_df = df[
        (df["catch"] == True) &
        (df["delta_v"] != 0)
    ].sort_values([x_col, "agent_type"], ascending=[True, False])

    catch_better_df = aggregate_data_by_seed(
        caught_df,
        group_cols=group_cols,
        target_col=target_col,
    )

    # Optionally build a filtered seed-level dataframe
    filtered_seed_df: Optional[pd.DataFrame]

    if filter_value is not None:
        filtered_group_cols = group_cols.copy()
        if "delta_v" not in filtered_group_cols:
            filtered_group_cols.insert(2, "delta_v")

        filtered_caught_df = caught_df[
            caught_df[x_col] == filter_value
        ].sort_values([x_col, "agent_type"], ascending=[True, False])

        filtered_seed_df = aggregate_data_by_seed(
            filtered_caught_df,
            group_cols=filtered_group_cols,
            target_col=target_col,
        )

        if "delta_v" in filtered_seed_df.columns:
            filtered_seed_df["delta_v"] = filtered_seed_df["delta_v"].astype(str)

    else:
        filtered_seed_df = None

    return catch_better_df, filtered_seed_df