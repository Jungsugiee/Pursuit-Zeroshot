import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Exchangeable
import patsy
from scipy.special import expit
from scipy.stats import ttest_ind, shapiro, wilcoxon, ttest_1samp, ttest_rel
from typing import List, Optional, Tuple, Dict, Sequence, Any, Literal, Union
from pathlib import Path

# --------------------------------------------------
# I.O
# --------------------------------------------------
def save_figure_stats(
    stats_data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    save_path: str | Path,
) -> None:
    """
    Save figure-level statistical results as a CSV file.

    Parameters
    ----------
    stats_data : pd.DataFrame or Dict[str, pd.DataFrame]
        Combined statistics dataframe.
    save_path : str or Path
        Output CSV path.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    # 1. If a single DataFrame is provided (maintains backward compatibility)
    if isinstance(stats_data, pd.DataFrame):
        stats_data.to_csv(save_path, index=False)
        
    # 2. If a dictionary is provided (save each panel separated by line breaks)
    elif isinstance(stats_data, dict):
        with open(save_path, 'w', encoding='utf-8') as f:
            for panel_name, df in stats_data.items():
                # Write the panel name as a header/separator for readability
                f.write(f"--- {panel_name} ---\n")
                
                # Write the panel's statistics (excluding the index)
                df.to_csv(f, index=False, lineterminator='\n')
                

# --------------------------------------------------
# Helper
# --------------------------------------------------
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

def get_significance(p):
    if p < 0.001: return '***'
    elif p < 0.01: return '**'
    elif p < 0.05: return '*'
    return 'n.s.'

# --------------------------------------------------
# Test
# --------------------------------------------------

def calculate_rmse_statistics(
    df: pd.DataFrame, 
    group_cols: List[str] = ['agent', 'Time_Num'], 
    target_col: str = 'RMSE'
) -> pd.DataFrame:
    """
    Calculates Mean and Standard Error (SEM) for the target column.
        
    Returns:
        pd.DataFrame: A merged dataframe containing both Mean and SEM.
    """
    # Calculate Mean
    mean_df = df.groupby(group_cols)[target_col].mean().reset_index(name='Mean')
    
    # Calculate Standard Error of the Mean (SEM)
    sem_df = df.groupby(group_cols)[target_col].sem().reset_index(name='SEM')
    
    # Merge results into a single clean DataFrame
    stats_data = pd.merge(mean_df, sem_df, on=group_cols)
    
    return stats_data

def make_chunk_rates(trials, chunk_size, random_state=0, shuffle=True):
    """Convert 0/1 trials into chunk-level success rates."""
    x = np.asarray(trials, dtype=float)
    rng = np.random.default_rng(random_state)
    if shuffle:
        x = rng.permutation(x)

    n_chunks = len(x) // chunk_size
    if n_chunks == 0:
        return np.array([])

    x = x[: n_chunks * chunk_size]
    chunks = x.reshape(n_chunks, chunk_size)
    return chunks.mean(axis=1)

def perm_test_diff_means(control_data, exp_data, n_permutations=100000, alternative="greater", random_state=0):
    """Unpaired label-shuffle permutation test on unit-level values."""
    control_data = np.asarray(control_data, float)
    exp_data = np.asarray(exp_data, float)
    if control_data.size == 0 or exp_data.size == 0:
        return np.nan, np.nan

    obs = control_data.mean() - exp_data.mean()
    pooled = np.concatenate([control_data, exp_data])
    n_x = control_data.size
    rng = np.random.default_rng(random_state)

    stats = np.empty(n_permutations, float)
    for i in range(n_permutations):
        perm = rng.permutation(pooled)
        stats[i] = perm[:n_x].mean() - perm[n_x:].mean()

    if alternative == "two-sided":
        count = np.sum(np.abs(stats) >= np.abs(obs))
    elif alternative == "greater":
        count = np.sum(stats >= obs)
    elif alternative == "less":
        count = np.sum(stats <= obs)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater', 'less'")

    p = (count + 1) / (n_permutations + 1)
    return obs, p

def _make_chunk_rates(
    trials: np.ndarray,
    chunk_size: int,
    rng: np.random.Generator,
    shuffle: bool = True
) -> np.ndarray:
    """Raw 0/1 trials -> chunk-level success rates."""
    x = np.asarray(trials, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.array([], dtype=float)

    if shuffle:
        x = rng.permutation(x)

    n_chunks = x.size // chunk_size
    if n_chunks == 0:
        return np.array([], dtype=float)

    x = x[: n_chunks * chunk_size]
    return x.reshape(n_chunks, chunk_size).mean(axis=1)


def unparied_permutation_test(
    control_units: np.ndarray,
    exp_units: np.ndarray,
    n_permutations: int,
    alternative: str,
    rng: np.random.Generator
) -> (float, float):
    """
    Unpaired permutation test (label-shuffle) on unit-level values.
    Returns: (obs_diff, p_value) where obs_diff = mean(exp) - mean(control)
    """
    c = np.asarray(control_units, dtype=float)
    e = np.asarray(exp_units, dtype=float)
    c = c[~np.isnan(c)]
    e = e[~np.isnan(e)]

    if c.size == 0 or e.size == 0:
        return np.nan, np.nan

    obs = e.mean() - c.mean()

    pooled = np.concatenate([c, e])
    n_c = c.size

    stats = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        perm = rng.permutation(pooled)
        stats[i] = perm[n_c:].mean() - perm[:n_c].mean()

    if alternative == "two-sided":
        count = np.sum(np.abs(stats) >= np.abs(obs))
    elif alternative == "greater":
        count = np.sum(stats >= obs)
    elif alternative == "less":
        count = np.sum(stats <= obs)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    # +1 correction (avoid p=0)
    p = (count + 1) / (n_permutations + 1)
    return obs, p


def chunk_permutation(
    control_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    value_col: str,
    group_col: str,       # kept for interface parity; this function is for agent vs monkey
    alternative: str = "two-sided",
    n_permutations: int = 100000,
    experiment_tag: str = "Experiment_1",
    random_state: int = 1,
    save_path: Optional[str] = None,
    chunk_size: int = 50,                    # match agent evaluation budget per seed
    n_chunkings: int = 200,                  # repeat random chunking because order/session is unknown
    shuffle_trials: bool = True,
) -> pd.DataFrame:
    """
    Agent vs Monkey comparison when:
      - control_df contains monkey raw trials in `value_col` (0/1 per trial),
      - exp_df contains agent seed-level success rates in `value_col` (one row per seed).

    For each group (and Total):
      - Convert monkey raw trials into chunk-level success rates (chunk_size).
      - Compare agent seed-level rates vs monkey chunk-level rates using unpaired permutation test.
      - Repeat random chunking n_chunkings times; report robust summaries (median p, etc.).

    Returns a results DataFrame aligned with perform_group_resampling().
    """
    results: List[Dict[str, Any]] = []

    groups_to_test = ["Total"]
    if group_col in control_df.columns:
        groups_to_test += sorted(control_df[group_col].dropna().unique().tolist())

    rng_master = np.random.default_rng(random_state)

    for group in groups_to_test:
        # Select monkey raw trials (control) and agent seed rates (exp)
        if group == "Total":
            monkey_trials = control_df[value_col].dropna().values
            agent_rates = exp_df[value_col].dropna().values
        else:
            monkey_trials = control_df[control_df[group_col] == group][value_col].dropna().values
            agent_rates = exp_df[exp_df[group_col] == group][value_col].dropna().values

        if monkey_trials.size == 0 or agent_rates.size == 0:
            continue

        # Repeat random chunking
        diffs = []
        pvals = []
        n_chunks_list = []

        for _ in range(n_chunkings):
            rng_chunk = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            monkey_units = _make_chunk_rates(
                trials=monkey_trials,
                chunk_size=chunk_size,
                rng=rng_chunk,
                shuffle=shuffle_trials
            )
            if monkey_units.size == 0:
                break

            rng_perm = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            obs_diff, p = unparied_permutation_test(
                control_units=monkey_units,
                exp_units=agent_rates,
                n_permutations=n_permutations,
                alternative=alternative,
                rng=rng_perm
            )
            diffs.append(obs_diff)
            pvals.append(p)
            n_chunks_list.append(monkey_units.size)

        if len(pvals) == 0:
            continue

        diffs = np.asarray(diffs, dtype=float)
        pvals = np.asarray(pvals, dtype=float)

        # Robust summaries across chunkings
        diff_summary = float(np.median(diffs))
        p_summary = float(np.median(pvals))

        # For reporting means/SD, pick one representative chunking (median p)
        rng_rep = np.random.default_rng(random_state + 999)  # deterministic representative build
        monkey_units_rep = _make_chunk_rates(
            trials=monkey_trials,
            chunk_size=chunk_size,
            rng=rng_rep,
            shuffle=shuffle_trials
        )

        # Build row
        test_name = f"Unpaired Permutation on {chunk_size}-trial chunks ({alternative})"

        results.append({
            "Experiment_ID": experiment_tag,
            "Test_Type": test_name,
            "Group": group,

            # N reporting: control uses chunk units; exp uses seeds
            "N_Control": int(monkey_units_rep.size),
            "Mean_Control": float(np.mean(monkey_units_rep)),
            "SD_Control": float(np.std(monkey_units_rep, ddof=1)) if monkey_units_rep.size > 1 else np.nan,

            "N_Exp": int(agent_rates.size),
            "Mean_Exp": float(np.mean(agent_rates)),
            "SD_Exp": float(np.std(agent_rates, ddof=1)) if agent_rates.size > 1 else np.nan,

            # Observed diff & p-value are summarized across chunkings
            "Observed_Diff": diff_summary,
            "P-Value": p_summary,
            "Significance": get_significance(p_summary),

            # Optional diagnostics (can drop if you want strict column parity)
            "Chunk_Size": int(chunk_size),
            "N_Chunkings": int(len(pvals)),
            "Chunks_per_chunking_median": int(np.median(n_chunks_list)),
            "P_min": float(np.min(pvals)),
            "P_max": float(np.max(pvals)),
        })

    results_df = pd.DataFrame(results)

    # Round the same way (only if columns exist)
    cols_to_round = [c for c in ["Mean_Control", "SD_Control", "Mean_Exp", "SD_Exp", "Observed_Diff"] if c in results_df.columns]
    if len(cols_to_round) > 0 and not results_df.empty:
        results_df[cols_to_round] = results_df[cols_to_round].round(4)

    if save_path:
        file_exists = os.path.isfile(save_path)
        mode = "a" if file_exists else "w"
        header = not file_exists
        results_df.to_csv(save_path, mode=mode, header=header, index=False)

    return results_df

def paired_permutation_test(
    exp_data, control_data,
    n_permutations=100000,
    alternative='two-sided',
    random_state=0
):
    """
    Paired sign-flip permutation test on per-seed data.
    """
    exp_data = np.asarray(exp_data, dtype=float)
    control_data = np.asarray(control_data, dtype=float)
    
    if control_data.size == 0 or exp_data.size == 0:
        return np.nan, np.nan
    if control_data.size != exp_data.size:
        raise ValueError("control_data and exp_data must be paired (same length).")

    diff = exp_data - control_data
    obs_diff = diff.mean()

    rng = np.random.default_rng(random_state)
    perm_stats = np.empty(n_permutations, dtype=float)

    for i in range(n_permutations):
        signs = rng.choice([-1, 1], size=diff.size)
        perm_stats[i] = (diff * signs).mean()

    if alternative == 'two-sided':
        count = np.sum(np.abs(perm_stats) >= np.abs(obs_diff))
    elif alternative == 'greater':
        count = np.sum(perm_stats >= obs_diff)
    elif alternative == 'less':
        count = np.sum(perm_stats <= obs_diff)
    else:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    p_val = (count + 1) / (n_permutations + 1)
    return obs_diff, p_val

def compared_paried_performance(
    control_df: pd.DataFrame, 
    exp_df: pd.DataFrame, 
    value_col: str, 
    group_col: str, 
    seed_col: Optional[str] = None,
    test_method: str = 'permutation',
    alternative: str = 'two-sided',  
    n_permutations: int = 100000,
    experiment_tag: str = 'Experiment_1',
    random_state: int = 1, 
    save_path: Optional[str] = None
) -> pd.DataFrame:
    
    results = []
    groups_to_test = ['Total']
    if group_col in control_df.columns:
        groups_to_test += sorted(control_df[group_col].unique().tolist())

    for group in groups_to_test:
        if group == 'Total':
            sub_ctrl = control_df.copy()
            sub_exp = exp_df.copy()
        else:
            sub_ctrl = control_df[control_df[group_col] == group].copy()
            sub_exp = exp_df[exp_df[group_col] == group].copy()

        if seed_col and (seed_col in sub_ctrl.columns) and (seed_col in sub_exp.columns):
            merged = pd.merge(
                sub_ctrl[[seed_col, value_col]], 
                sub_exp[[seed_col, value_col]], 
                on=seed_col, 
                suffixes=('_ctrl', '_exp')
            ).dropna()
            
            data_ctrl = merged[f'{value_col}_ctrl'].values
            data_exp = merged[f'{value_col}_exp'].values
        
        else:
            data_ctrl = sub_ctrl[value_col].dropna().values
            data_exp = sub_exp[value_col].dropna().values

            min_len = min(len(data_ctrl), len(data_exp))
            data_ctrl = data_ctrl[:min_len]
            data_exp = data_exp[:min_len]
        if len(data_ctrl) == 0 or len(data_exp) == 0:
            continue
        dof = np.nan
        if test_method == 'wilcoxon':
            if np.allclose(data_exp, data_ctrl):
                stat = 0
                p_val = 1.0
            else:
                w, p_val = wilcoxon(data_exp, data_ctrl, alternative=alternative)
                diff = data_exp - data_ctrl
                diff = diff[diff != 0]
                n = len(diff)
                mu = n * (n + 1) / 4
                sigma = np.sqrt(n * (n + 1) * (2*n +1) / 24)
                stat = (w - mu - 0.5 * np.sign(w - mu)) / sigma
            # Wilcoxon is nonparametric; there is no classical degree of
            # freedom to report, same convention as the permutation branch.
            test_name = f"Wilcoxon ({alternative})"
        elif test_method == 'paired_t':
            test_result = ttest_rel(data_exp, data_ctrl, alternative=alternative)
            stat = test_result.statistic
            p_val = test_result.pvalue
            dof = getattr(test_result, 'df', len(data_exp) - 1)
            test_name = f"Paired t-test ({alternative})"
        else:
            diff, p_val = paired_permutation_test(data_exp, data_ctrl, n_permutations, alternative, random_state)
            test_name = f"Permutation ({alternative})"
            
        results.append({
            "Experiment_ID": experiment_tag,
            "Test_Type": test_name,
            "Group": group,
            "N_Control": len(data_ctrl),
            "Mean_Control": np.mean(data_ctrl),
            "SD_Control": np.std(data_ctrl, ddof=1),
            "N_Exp": len(data_exp),
            "Mean_Exp": np.mean(data_exp),
            "SD_Exp": np.std(data_exp, ddof=1),
            "Degree_of_Freedom": dof,
            "Statistic": stat if test_method in ['wilcoxon', 'paired_t'] else diff,
            "P-Value": p_val,
            "Significance": get_significance(p_val)
        })

    results_df = pd.DataFrame(results)
    
    cols_to_round = ['Mean_Control', 'SD_Control', 'Mean_Exp', 'SD_Exp']
    results_df[cols_to_round] = results_df[cols_to_round].round(4)

    if save_path:
        file_exists = os.path.isfile(save_path)
        mode = 'a' if file_exists else 'w'
        header = not file_exists 
        results_df.to_csv(save_path, mode=mode, header=header, index=False)

    return results_df

def perform_threshold_test(
    data: pd.DataFrame,
    target_col: str, 
    threshold: float,
    timestep: int = 8,
    experiment_tag: str = "Experiment_1",
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Performs One-Sample T-test (or Wilcoxon) to check if data is significantly LESS than a threshold.
       
    Returns:
        pd.DataFrame: Summary of the statistical test.
    """
    
    target_data = data[target_col]
    clean_data = np.array(target_data)
    clean_data = clean_data[~np.isnan(clean_data)]
    n = len(clean_data)
    
    mean_val = np.mean(clean_data)
    std_val = np.std(clean_data, ddof=1)

    # 2. Shapiro-Wilk
    shapiro_stat, shapiro_p = shapiro(clean_data)
    is_normal = shapiro_p > 0.05
    
    # Alternative='less' -> Data < Threshold
    if is_normal:
        # satisfied with normalization: One-Sample T-test
        test_type = "One-Sample T-test"
        stat, p_val = ttest_1samp(clean_data, popmean=threshold, alternative='less')
    else:
        
        test_type = "Wilcoxon Signed-Rank"
        w, p_val = wilcoxon(clean_data - threshold, alternative='less')
        n = len(clean_data - threshold)
        mu = n * (n + 1) / 4            
        sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24) 

        stat = (w - mu) / sigma

    result = {
        "Experiment_ID": experiment_tag,
        "Timestep": timestep,
        "N": n,
        "Mean_RMSE": mean_val,
        "SD_RMSE": std_val,
        "Threshold (Radius)": threshold,
        "Normality_P": shapiro_p, 
        "Test_Type": test_type,
        "Statistic": stat,
        "P-Value": p_val,
        "Significance": get_significance(p_val)
    }
    
    results_df = pd.DataFrame([result])
    
    cols_to_round = ['Mean_RMSE', 'SD_RMSE', 'Statistic', 'Normality_P']
    results_df[cols_to_round] = results_df[cols_to_round].round(4)

    if save_path:
        file_exists = os.path.isfile(save_path)
        mode = 'a' if file_exists else 'w'
        header = not file_exists 
        results_df.to_csv(save_path, mode=mode, header=header, index=False)
        print(f"Saved result to {save_path}")

    return results_df

def perform_unpaired_tests(
    control_df: pd.DataFrame, 
    exp_df: pd.DataFrame, 
    value_col: str, 
    group_col: str, 
    equal_var: bool = False,
    experiment_tag: str = "Experiment_1",
    save_path: Optional[str] = None,
    n_permutations: int = 100000,
    random_state: int = 1,
    test_method: str = 't-test',
    alternative: str = 'two-sided',
    inculde_total: bool = False
) -> pd.DataFrame:
    """
    Performs Permutation test, Welch's t-test (or Student's t-test) or TWO-way ANOVA between two groups.
    
    Returns:
        pd.DataFrame: A summary table containing T-stats, P-values, and descriptive stats.
    """
    results = []
    rng_master = np.random.default_rng(random_state)

    control_groups = set(control_df[group_col].dropna().unique().tolist())
    exp_groups = set(exp_df[group_col].dropna().unique().tolist())
    groups_to_test = sorted(control_groups.intersection(exp_groups))

    if inculde_total:
        groups_to_test = ['Total'] + groups_to_test

    for group in groups_to_test:
        if group == 'Total':
            # Use full datasets
            data_ctrl = control_df[value_col]
            data_exp = exp_df[value_col]
        else:
            # Filter by group (using string containment as per original logic)
            # Note: Ensure regex=False if special characters exist in group names
            data_ctrl = control_df.loc[control_df[group_col] == group, value_col]
            data_exp = exp_df.loc[exp_df[group_col] == group, value_col]
        dof = None

        # Skip if empty data
        if len(data_ctrl) == 0 or len(data_exp) == 0:
            continue
        if test_method == "t-test":
            # nan_policy='omit' ensures NaNs don't break the test
            test_result = ttest_ind(data_exp, data_ctrl, equal_var=equal_var, nan_policy='omit')
            t_stat = test_result.statistic
            p_val = test_result.pvalue

            if hasattr(test_result, 'df'):
                dof = test_result.df
            else: 
                dof = len(data_exp) + len(data_ctrl) - 2
            test_name = f"Welch's t-test {alternative}"
        elif test_method == "permutation":
            
            rng_perm = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            obs_diff, p_val = unparied_permutation_test(
                    control_units=data_ctrl,
                    exp_units=data_exp,
                    n_permutations=n_permutations,
                    alternative=alternative,
                    rng=rng_perm
                )
            test_name = f"Permutation {alternative}"
            dof = np.nan

        results.append({
            "Experiment_ID": experiment_tag,
            "Test_Type": test_name,
            "Group": group,
            "N_Control": len(data_ctrl),
            "Mean_Control": data_ctrl.mean(),
            "SD_Control": data_ctrl.std(),
            "N_Exp": len(data_exp),
            "Mean_Exp": data_exp.mean(),
            "SD_Exp": data_exp.std(),
            "Degree_of_Freedom": dof, 
            "T-Statistic": t_stat if test_method == 't-test' else obs_diff,
            "P-Value": p_val,
            "Significance": get_significance(p_val)
        })
 
    results_df = pd.DataFrame(results)

    # Format columns for cleaner display
    # (Optional: Rounding numbers)
    cols_to_round = ['Mean_Control', 'SD_Control', 'Mean_Exp', 'SD_Exp', 'T-Statistic']
    results_df[cols_to_round] = results_df[cols_to_round].round(3)

    if save_path:
        # Check if file already exists
        file_exists = os.path.isfile(save_path)
        
        # Mode: 'a' (append) if exists, 'w' (write) if new
        mode = 'a' if file_exists else 'w'
        
        # Header: Write header only if creating a new file
        header = not file_exists 
        
        results_df.to_csv(save_path, mode=mode, header=header, index=False)

    return results_df

def report_sign_flip_permutation(
    data: Any,
    target_col: str, 
    chance_level: float = 0.5,
    save_path: Optional[str] = None,
    experiment_tag: str = "Cosine_Sim_Analysis",
    n_boot: int = 10000,
    ci: float = 95.0,
    rng_seed: int = 0,
    alternative: str = "greater",
    n_perm: int = 200000
) -> pd.DataFrame:
    """
    Calculates sign-filp Permutation stats (Mean, Bootstrap CI, Permutation P-value) 
    and appends the results to a CSV file.

    Returns:
        pd.DataFrame: A single-row dataframe with the statistical summary.
    """
    
    chance_level = chance_level
    x = data[target_col].to_numpy()
    
    # Calculate Mean
    mean_val = float(np.mean(x)) if len(x) > 0 else np.nan

    ci_lo, ci_hi = bootstrap_mean_ci(x, n_boot=n_boot, ci=ci, seed=rng_seed)

    p_value, _ = signflip_test_mean(
        x, mu0=chance_level, alternative=alternative, n_perm=n_perm, seed=rng_seed
    )

    result_data = {
        "Experiment_ID": experiment_tag,
        "N_Samples": len(x),
        "Mean_Similarity": round(mean_val, 4),
        "CI_Lower": round(ci_lo, 4),
        "CI_Upper": round(ci_hi, 4),
        "CI_Level": f"{ci}%",
        "P-Value": round(p_value, 6) if p_value >= 0.001 else f"{p_value:.2e}", # Scientific notation for small p
        "Significance": get_significance(p_value),
        "Alternative": alternative,
        "N_Boot": n_boot,
        "N_Perm": n_perm,
        "Seed": rng_seed
    }
    
    results_df = pd.DataFrame([result_data])

    if save_path:
        file_exists = os.path.isfile(save_path)
        mode = 'a' if file_exists else 'w'
        header = not file_exists
        
        results_df.to_csv(save_path, mode=mode, header=header, index=False)

    return results_df


def signflip_test_mean(
    x: Sequence[float],
    mu0: float = 0.0,
    alternative: str = "greater",
    n_perm: int = 200000,
    seed: int = 0,
) -> Tuple[float, float]:
    """
    One-sample randomization test using sign-flips around mu0.
    Good when per-seed deviations are roughly symmetric.

    H0: E[x] = mu0

    alternative: 'greater', 'less', 'two-sided'

    Returns
    -------
    (p_value, observed_mean)
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (np.nan, np.nan)

    rng = np.random.default_rng(seed)
    centered = x - mu0
    obs = centered.mean()

    signs = rng.choice([-1.0, 1.0], size=(n_perm, n), replace=True)
    null_stats = (signs * centered).mean(axis=1)

    if alternative == "greater":
        p = (np.sum(null_stats >= obs) + 1) / (n_perm + 1)
    elif alternative == "less":
        p = (np.sum(null_stats <= obs) + 1) / (n_perm + 1)
    elif alternative == "two-sided":
        p = (np.sum(np.abs(null_stats) >= abs(obs)) + 1) / (n_perm + 1)
    else:
        raise ValueError("alternative must be one of: 'greater', 'less', 'two-sided'")

    return (float(p), float(x.mean()))

def report_cosine_similarity_stats(
    ref_vec: Any,
    agent_vec: Any,
    save_path: Optional[str] = None,
    experiment_tag: str = "Cosine_Sim_Analysis",
    n_boot: int = 10000,
    ci: float = 95.0,
    rng_seed: int = 0,
    alternative: str = "greater",
    n_perm: int = 200000
) -> pd.DataFrame:
    """
    Calculates cosine similarity stats (Mean, Bootstrap CI, Permutation P-value) 
    and appends the results to a CSV file.

    Returns:
        pd.DataFrame: A single-row dataframe with the statistical summary.
    """
    
    cos_df = cosine_similarities_to_reference(ref_vec=ref_vec, seed_to_mat=agent_vec)
    x = cos_df["cos_sim"].to_numpy()
    
    # Calculate Mean
    mean_val = float(np.mean(x)) if len(x) > 0 else np.nan

    ci_lo, ci_hi = bootstrap_mean_ci(x, n_boot=n_boot, ci=ci, seed=rng_seed)

    p_value, _ = signflip_test_mean(
        x, mu0=0.0, alternative=alternative, n_perm=n_perm, seed=rng_seed
    )

    result_data = {
        "Experiment_ID": experiment_tag,
        "N_Samples": len(x),
        "Mean_Similarity": round(mean_val, 4),
        "CI_Lower": round(ci_lo, 4),
        "CI_Upper": round(ci_hi, 4),
        "CI_Level": f"{ci}%",
        "P-Value": round(p_value, 6) if p_value >= 0.001 else f"{p_value:.2e}", # Scientific notation for small p
        "Significance": get_significance(p_value),
        "Alternative": alternative,
        "N_Boot": n_boot,
        "N_Perm": n_perm,
        "Seed": rng_seed
    }
    
    results_df = pd.DataFrame([result_data])

    if save_path:
        file_exists = os.path.isfile(save_path)
        mode = 'a' if file_exists else 'w'
        header = not file_exists
        
        results_df.to_csv(save_path, mode=mode, header=header, index=False)

    return results_df


def report_model_regression_result(
    df: pd.DataFrame,
    formula: str,
    target_term: str,
    model_type: str = "LMM",
    group_col: Optional[str] = None,   # Required for LMM / GEE
    family: Optional[Any] = None,      # Required for GLM / GEE when needed
    save_path: Optional[str] = None,
    experiment_tag: str = "Model_Analysis"
) -> pd.DataFrame:
    """
    Fit a statistical model (OLS, LMM, GLM, or GEE) and return summary
    statistics for a specific target term.

    Supported model types
    ---------------------
    - "OLS" : Ordinary Least Squares regression
    - "LMM" : Linear Mixed Model
    - "GLM" : Generalized Linear Model
    - "GEE" : Generalized Estimating Equations

    Returns:
        A one-row dataframe containing the extracted model statistics.
        Returns an empty dataframe if fitting fails or target_term is absent.
    """

    model_type = model_type.upper()

    try:
        if model_type == "OLS":
            model = smf.ols(formula, data=df)
            result = model.fit()

        elif model_type == "LMM":
            if group_col is None:
                raise ValueError("For LMM, `group_col` must be provided.")
            model = smf.mixedlm(formula, data=df, groups=df[group_col])
            result = model.fit()

        elif model_type == "GLM":
            if family is None:
                family = sm.families.Gaussian()
            model = smf.glm(formula, data=df, family=family)
            result = model.fit()

        elif model_type == "GEE":
            if group_col is None:
                raise ValueError("For GEE, `group_col` must be provided.")
            if family is None:
                family = sm.families.Gaussian()
            model = smf.gee(
                formula=formula,
                groups=df[group_col],
                data=df,
                family=family,
                cov_struct=sm.cov_struct.Exchangeable(),
            )
            result = model.fit()

        else:
            raise ValueError("model_type must be one of: 'OLS', 'LMM', 'GLM', 'GEE'.")

    except Exception as e:
        print(f"Model fitting failed: {e}")
        return pd.DataFrame()

    try:
        coef = result.params[target_term]
        p_val = result.pvalues[target_term]
        std_err = result.bse[target_term]

        # statsmodels uses t-values for OLS, and often z-like values for
        # LMM / GLM / GEE summaries depending on the model.
        test_stat = result.tvalues[target_term]

        # Residual df is available for OLS / LMM / GLM, but often less meaningful for GEE
        dof = getattr(result, "df_resid", np.nan)

        conf_int = result.conf_int().loc[target_term]
        ci_lower, ci_upper = conf_int[0], conf_int[1]

        is_logistic = (
            model_type in ["GLM", "GEE"]
            and isinstance(family, sm.families.Binomial)
        )
        odds_ratio = np.exp(coef) if is_logistic else np.nan

    except KeyError:
        print(f"Error: term '{target_term}' not found in model results.")
        print(f"Available terms: {list(result.params.index)}")
        return pd.DataFrame()

    result_data = {
        "Experiment_ID": experiment_tag,
        "Model_Type": model_type,
        "Formula": formula,
        "Group_By": group_col if group_col is not None else "None",
        "Term": target_term,
        "Degree_of_Freedom": dof,
        "Coefficient": round(coef, 8),
        "Odds_Ratio": round(odds_ratio, 4) if not np.isnan(odds_ratio) else "-",
        "Std_Error": round(std_err, 8),
        "Test_Statistic": round(test_stat, 8),
        "P_Value": p_val,
        "CI_95_Lower": round(ci_lower, 8),
        "CI_95_Upper": round(ci_upper, 8),
        "Significance": get_significance(p_val),
        "N_Obs": int(result.nobs),
    }

    results_df = pd.DataFrame([result_data])

    if save_path:
        file_exists = os.path.isfile(save_path)
        results_df.to_csv(
            save_path,
            mode="a" if file_exists else "w",
            header=not file_exists,
            index=False,
        )

    return results_df

def calculate_summary_statistics(
    seed_df: pd.DataFrame,
    group_cols: List[str] = ['sizes', 'agent_type'],
    target_col: str = "catch",
    save_path: Optional[str] = None,
    experiment_tag: str = "Environment_Size_Analysis" 
) -> pd.DataFrame:
    """
    Calculates Mean and Standard Error (SEM) and optionally saves/appends to a CSV.
    This dataframe serves as the 'Source Data' for the figure.
    """

    mean_df = seed_df.groupby(group_cols)[target_col].mean().reset_index(name='Mean')
    
    sem_df = seed_df.groupby(group_cols)[target_col].sem().reset_index(name='SEM')
    
    stats_df = pd.merge(mean_df, sem_df, on=group_cols)
    
    # Adding timestamp and tag helps when multiple experiments are saved in one file
    stats_df.insert(0, "Experiment_ID", experiment_tag)
    stats_df["Target_Variable"] = target_col # Identify what is being measured

    if save_path:
        file_exists = os.path.isfile(save_path)
        mode = 'a' if file_exists else 'w'
        header = not file_exists
        
        stats_df.to_csv(save_path, mode=mode, header=header, index=False)

    
    return stats_df


# -----------------------------
# Fit GEE TEST FOR Supplemtary figure 2
# -----------------------------
def gee_fit(
    df: pd.DataFrame,
    formula: str,
    group_col: str,
    family: Literal["binomial", "poisson"] = "binomial",
    cov_struct=None
):
    if cov_struct is None:
        cov_struct = Exchangeable()

    fam = sm.families.Binomial() if family == "binomial" else sm.families.Poisson()

    model = smf.gee(
        formula=formula,
        groups=group_col,
        data=df,
        family=fam,
        cov_struct=cov_struct
    )
    return model.fit()


# -----------------------------
# Prediction + 95% CI from fitted GEE
#    (CI computed on linear predictor; transformed to response scale)
# -----------------------------
def gee_predict_ci(
    res,
    new_df: pd.DataFrame,
    z: float = 1.96,  # 95% CI
) -> pd.DataFrame:
    """
    Returns new_df with columns:
      pred, lo, hi
    """
    design_info = res.model.data.design_info
    X = patsy.build_design_matrices([design_info], new_df, return_type="dataframe")[0]

    beta = res.params.values
    V = res.cov_params().values  # robust covariance
    eta = X.values @ beta
    se_eta = np.sqrt(np.sum((X.values @ V) * X.values, axis=1))  

    eta_lo = eta - z * se_eta
    eta_hi = eta + z * se_eta

    fam = res.model.family
    if isinstance(fam, sm.families.Binomial):
        pred = expit(eta)
        lo = expit(eta_lo)
        hi = expit(eta_hi)
    elif isinstance(fam, sm.families.Poisson):
        pred = np.exp(eta)
        lo = np.exp(eta_lo)
        hi = np.exp(eta_hi)
    else:
        # fallback
        pred = fam.link.inverse(eta)
        lo = fam.link.inverse(eta_lo)
        hi = fam.link.inverse(eta_hi)

    out = new_df.copy()
    out["pred"] = pred
    out["lo"] = lo
    out["hi"] = hi
    return out
