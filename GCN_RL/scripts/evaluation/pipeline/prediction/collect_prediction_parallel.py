from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml

from src.env.env import GymForager
from src.env.wrappers import ClipAction2Dim
from src.model.policy import GCNRNNActorCritic


# --------------------------------------------------
# Config
# --------------------------------------------------

@dataclass
class PredictionCondition:
    name: str
    prey_num: int
    source_type: str
    cp_type: int = 2
    t_start: int = 1
    t_end: int = 30


@dataclass
class PredictionConfig:
    output_root: str
    monkey_data_path: str
    models: Dict[str, str]
    conditions: List[Dict[str, Any]]
    random_seed: int = 43


# --------------------------------------------------
# I/O
# --------------------------------------------------

def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_parquet(path: str | Path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def ensure_variables(model_params: Any) -> dict:
    if isinstance(model_params, dict) and "params" in model_params:
        return model_params
    return {"params": model_params}

# --------------------------------------------------
# Helper
# --------------------------------------------------

def to_batch_vector(x, batch_size: int, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 0:
        return np.full((batch_size,), float(x), dtype=np.float32)

    if x.ndim == 1:
        if x.shape[0] != batch_size:
            raise ValueError(f"{name} has shape {x.shape}, expected ({batch_size},)")
        return x.astype(np.float32)

    if x.ndim == 2 and x.shape[1] == 1:
        return x[:, 0].astype(np.float32)

    raise ValueError(f"{name} must be shape ({batch_size},) or ({batch_size},1), got {x.shape}")

def get_sample_start_idx(
    episode_array: np.ndarray,
    *,
    global_sample_idx: int,
    max_t: int,
    random_seed: int,
) -> int:
    """
    Deterministically choose one valid start index for a given sample.

    This choice depends only on:
    - random_seed
    - global_sample_idx
    - episode length
    """
    if episode_array.shape[0] <= max_t + 1:
        raise ValueError("Episode is too short for the requested prediction horizon.")

    sample_rng = np.random.default_rng(random_seed + global_sample_idx)
    return int(sample_rng.integers(1, episode_array.shape[0] - max_t))

# --------------------------------------------------
# Model
# --------------------------------------------------

def build_prediction_model(
    model_params: dict,
    model_config: dict,
    prey_num: int,
) -> tuple[GCNRNNActorCritic, dict, dict]:
    """
    Build the prediction model and prepare the evaluation config dictionary.
    """
    config_dict = dict(model_config)
    graph_type = config_dict["graph_type"] if config_dict["graph_type"] is not None else "None"

    config_dict.update(
        {
            "prey_num": prey_num,
            "x_pixels": 1920,
            "y_pixels": 1080,
            "obs_type_key": "random_array",
        }
    )

    model = GCNRNNActorCritic(
        num_actions=2,
        node_out=config_dict["node_out"],
        rnn_hidden_dim=config_dict["rnn_hidden_dim"],
        rnn_num_layers=config_dict["rnn_num_layers"],
        head_hidden_dim=config_dict["head_hidden_dim"],
        attn_activation=config_dict["attn_activation"],
        evaluation=True,
        num_heads=config_dict["num_heads"],
        graph_type=graph_type,
        temperature=config_dict["temperature"],
    )

    return model, ensure_variables(model_params), config_dict

def build_prediction_env(config_dict: dict):
    """
    Build env once for one condition.
    """
    env = GymForager(
        prey_num=config_dict["prey_num"],
        obs_type_key=config_dict["obs_type_key"],
        compared_test=2,   # actual compared_test is handled through params/test_position usage
        x_pixels=config_dict["x_pixels"],
        y_pixels=config_dict["y_pixels"],
        prey_slowest_speed=10,
    )
    env = ClipAction2Dim(env)
    env_params = env.default_params
    return env, env_params

def load_model_bundle(model_dir: str | Path, prey_num: int):
    model_dir = Path(model_dir)
    model_params = load_pickle(model_dir / "runner_state.pickle")
    model_config = load_json(model_dir / "config.json")
    return build_prediction_model(model_params, model_config, prey_num)


# --------------------------------------------------
# Monkey sample -> compared_position
# --------------------------------------------------

def make_compared_position_from_sample(
    episode_array: np.ndarray,
    start_idx: int,
    prey_num: int,
):
    """
    Build the compared-position tuple used to initialize the env.
    """
    xy_speed = np.array(
        episode_array[start_idx][:2] - episode_array[start_idx - 1][:2]
    )

    prey_states = []

    # prey 1
    prey_states.append(
        [
            episode_array[start_idx][3],
            episode_array[start_idx][2],
            (episode_array[start_idx][10] * 4) + 10,
            1.0,
            episode_array[start_idx][3] - episode_array[start_idx - 1][3],
            episode_array[start_idx][2] - episode_array[start_idx - 1][2],
        ]
    )

    # prey 2
    if prey_num > 1:
        prey_states.append(
            [
                episode_array[start_idx][5],
                episode_array[start_idx][4],
                (episode_array[start_idx][11] * 4) + 10,
                2.0,
                episode_array[start_idx][5] - episode_array[start_idx - 1][5],
                episode_array[start_idx][4] - episode_array[start_idx - 1][4],
            ]
        )

    compared_position = (
        np.array([episode_array[start_idx][0]]),
        np.array([episode_array[start_idx][1]]),
        np.array(prey_states).astype(np.int32),
        xy_speed,
    )
    return compared_position


def extract_actual_state_at_t(
    episode_array: np.ndarray,
    start_idx: int,
    t_step: int,
    prey_num: int,
) -> np.ndarray:
    """
    Extract actual future state from the monkey trajectory.
    The first two values are always the agent x/y coordinates.
    """
    idx = start_idx + t_step

    values = [
        episode_array[idx][0],  # agent x
        episode_array[idx][1],  # agent y
        episode_array[idx][3],  # prey1 x
        episode_array[idx][2],  # prey1 y
    ]

    if prey_num > 1:
        values.extend(
            [
                episode_array[idx][5],  # prey2 x
                episode_array[idx][4],  # prey2 y
            ]
        )

    return np.array(values, dtype=float)

def build_compared_position_batch(
    init_pos_list: Sequence[np.ndarray],
    prey_num: int,
    max_t: int,
    random_seed: int,
    chunk_start: int
):
    """
    Build batched compared_position and sampled start indices.
    
    Returns
    -------
    compared_position_batch
    start_indices
    valid_episodes
    global_indices
    """
    compared_positions = []
    start_indices = []
    valid_episodes = []
    global_indices = []

    for local_idx, episode_array in enumerate(init_pos_list):
        global_sample_idx = chunk_start + local_idx

        if episode_array.shape[0] <= max_t + 1:
            continue

        start_idx = get_sample_start_idx(
            episode_array=episode_array,
            global_sample_idx=global_sample_idx,
            max_t=max_t,
            random_seed=random_seed,
        )

        cp = make_compared_position_from_sample(
            episode_array=episode_array,
            start_idx=start_idx,
            prey_num=prey_num,
        )

        compared_positions.append(cp)
        start_indices.append(start_idx)
        valid_episodes.append(episode_array)
        global_indices.append(global_sample_idx)

    if len(compared_positions) == 0:
        empty = np.empty((0,), dtype=np.float32)
        return (empty, empty, empty, empty), np.empty((0,), dtype=np.int32), [], np.empty((0,), dtype=np.int32)

    agent_x = np.stack([cp[0] for cp in compared_positions], axis=0)
    agent_y = np.stack([cp[1] for cp in compared_positions], axis=0)
    prey_state = np.stack([cp[2] for cp in compared_positions], axis=0)
    xy_speed = np.stack([cp[3] for cp in compared_positions], axis=0)

    return (
        (agent_x, agent_y, prey_state, xy_speed),
        np.asarray(start_indices, dtype=np.int32),
        valid_episodes,
        np.asarray(global_indices, dtype=np.int32),
    )

# --------------------------------------------------
# Batched env_params
# --------------------------------------------------

def build_batched_env_params(
    base_env_params,
    compared_position_batch,
):
    """
    Build a batched env_params tree where each element has its own test_position.
    """
    agent_x_batch, agent_y_batch, prey_state_batch, xy_speed_batch = compared_position_batch
    batch_size = agent_x_batch.shape[0]

    params_list = []
    for i in range(batch_size):
        params_i = base_env_params.replace(
            test_position=(
                jnp.asarray(agent_x_batch[i]),
                jnp.asarray(agent_y_batch[i]),
                jnp.asarray(prey_state_batch[i]),
                jnp.asarray(xy_speed_batch[i]),
            )
        )
        params_list.append(params_i)

    batched_env_params = jax.tree_util.tree_map(
        lambda *xs: jnp.stack(xs),
        *params_list,
    )
    return batched_env_params

# --------------------------------------------------
# Batched rollout
# --------------------------------------------------
def compared_gym_batched(
    model_variables: dict,
    model: GCNRNNActorCritic,
    config_dict: dict,
    compared_test: int,
    compared_position_batch,
    global_indices: np.ndarray,
    random_seed: int,
    timestep: int = 1,
):
    """
    Run batched prediction rollouts with reproducible per-sample JAX keys.

    Parameters
    ----------
    global_indices : np.ndarray
        Global sample indices used to generate deterministic per-sample keys.
    random_seed : int
        Base random seed for key generation.

    Returns
    -------
    np.ndarray
        Rollout array with shape [B, T, 11]
    """
    batch_size = compared_position_batch[0].shape[0]
    if batch_size == 0:
        return np.empty((0, timestep, 11), dtype=np.float32)

    env = GymForager(
        prey_num=config_dict["prey_num"],
        obs_type_key=config_dict["obs_type_key"],
        compared_test=compared_test,
        x_pixels=config_dict["x_pixels"],
        y_pixels=config_dict["y_pixels"],
        prey_slowest_speed=10,
    )
    env = ClipAction2Dim(env)
    base_env_params = env.default_params

    batched_env_params = build_batched_env_params(
        base_env_params=base_env_params,
        compared_position_batch=compared_position_batch,
    )

    reset_batched = jax.jit(jax.vmap(env.reset, in_axes=(0, 0)))
    step_batched = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, 0)))

    @jax.jit
    def apply_batched(variables, observation, hidden, key):
        dist, _, new_hidden, aux = model.apply(
            variables,
            {"observation": observation[:, None, ...]},
            hidden,
            key=key,
        )
        return dist, new_hidden, aux

    base_key = jax.random.PRNGKey(random_seed)

    global_indices_jnp = jnp.asarray(global_indices, dtype=jnp.int32)
    reset_keys = jax.vmap(lambda i: jax.random.fold_in(base_key, i))(global_indices_jnp)

    observation, env_state = reset_batched(reset_keys, batched_env_params)
    hidden = model.initialize_carry(batch_size)

    rollout_steps = []

    for step_idx in range(timestep):
        apply_key = jax.random.fold_in(base_key, 10_000 + step_idx)
        sample_action_key = jax.random.fold_in(base_key, 20_000 + step_idx)

        env_step_keys = jax.vmap(
            lambda i: jax.random.fold_in(base_key, i + 30_000 + step_idx * 100)
        )(global_indices_jnp)

        dist, hidden, aux = apply_batched(
            model_variables,
            observation,
            hidden,
            apply_key,
        )

        action, _ = dist.sample_and_log_prob(seed=sample_action_key)
        if action.ndim == 3 and action.shape[1] == 1:
            action = action.squeeze(1)

        observation, env_state, reward, done, info = step_batched(
            env_step_keys,
            env_state,
            action,
            batched_env_params,
        )

        agent_x = np.asarray(env_state.pos_x, dtype=np.float32)
        agent_y = np.asarray(env_state.pos_y, dtype=np.float32)

        prey1_x = np.asarray(env_state.preys[:, 0, 1], dtype=np.float32)
        prey1_y = np.asarray(env_state.preys[:, 0, 0], dtype=np.float32)
        prey1_value = np.asarray(env_state.preys[:, 0, 2], dtype=np.float32)
        prey1_idx = np.asarray(env_state.preys[:, 0, 3], dtype=np.float32)

        if config_dict["prey_num"] > 1:
            prey2_x = np.asarray(env_state.preys[:, 1, 1], dtype=np.float32)
            prey2_y = np.asarray(env_state.preys[:, 1, 0], dtype=np.float32)
            prey2_value = np.asarray(env_state.preys[:, 1, 2], dtype=np.float32)
            prey2_idx = np.asarray(env_state.preys[:, 1, 3], dtype=np.float32)
        else:
            prey2_x = np.zeros((batch_size,), dtype=np.float32)
            prey2_y = np.zeros((batch_size,), dtype=np.float32)
            prey2_value = np.zeros((batch_size,), dtype=np.float32)
            prey2_idx = np.zeros((batch_size,), dtype=np.float32)

        target_rank = aux.get("target_rank", None)
        target_rank_np = np.asarray(target_rank)
        if config_dict["graph_type"] == "withoutGCN":
            # Target is not meaningful for this model variant.
            target = np.full((batch_size,), -1.0, dtype=np.float32)
        elif config_dict["attn_activation"] == "parallel_softmax":
            if target_rank_np.ndim == 1:
                target = target_rank_np.astype(np.float32)
            elif target_rank_np.ndim == 2:
                target = np.argmax(target_rank_np, axis=-1).astype(np.float32)
            else:
                raise ValueError(f"Unexpected target_rank shape: {target_rank_np.shape}")
        else:
            if target_rank_np.ndim == 0:
                target = np.full((batch_size,), float(target_rank_np), dtype=np.float32)
            elif target_rank_np.ndim == 1:
                target = target_rank_np.astype(np.float32)
            elif target_rank_np.ndim == 2 and target_rank_np.shape[1] == 1:
                target = target_rank_np[:, 0].astype(np.float32)
            else:
                raise ValueError(f"Unexpected target_rank shape: {target_rank_np.shape}")

        agent_x = to_batch_vector(agent_x, batch_size, "agent_x")
        agent_y = to_batch_vector(agent_y, batch_size, "agent_y")
        prey1_x = to_batch_vector(prey1_x, batch_size, "prey1_x")
        prey1_y = to_batch_vector(prey1_y, batch_size, "prey1_y")
        prey1_value = to_batch_vector(prey1_value, batch_size, "prey1_value")
        prey1_idx = to_batch_vector(prey1_idx, batch_size, "prey1_idx")
        prey2_x = to_batch_vector(prey2_x, batch_size, "prey2_x")
        prey2_y = to_batch_vector(prey2_y, batch_size, "prey2_y")
        prey2_value = to_batch_vector(prey2_value, batch_size, "prey2_value")
        prey2_idx = to_batch_vector(prey2_idx, batch_size, "prey2_idx")
        target = to_batch_vector(target, batch_size, "target")

        traj = np.stack(
            [
                agent_x,
                agent_y,
                prey1_x,
                prey1_y,
                prey1_value,
                prey1_idx,
                prey2_x,
                prey2_y,
                prey2_value,
                prey2_idx,
                target,
            ],
            axis=-1,
        )

        rollout_steps.append(traj)

    rollout = np.stack(rollout_steps, axis=1)
    return rollout

# --------------------------------------------------
# Batched record coleection
# --------------------------------------------------

def gather_prediction_records_batched(
    model_params: dict,
    model_config: dict,
    init_pos_list: Sequence[np.ndarray],
    source_type: str,
    *,
    cp_type: int = 2,
    prey_num: int = 1,
    t_range: range = range(1, 31),
    random_seed: int = 43,
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    if len(t_range) == 0:
        return []

    model, model_variables, config_dict = build_prediction_model(
        model_params=model_params,
        model_config=model_config,
        prey_num=prey_num,
    )

    max_t = max(t_range)
    records: list[dict[str, Any]] = []

    for chunk_start in range(0, len(init_pos_list), batch_size):
        chunk = init_pos_list[chunk_start : chunk_start + batch_size]

        (
            compared_position_batch,
            start_indices,
            valid_chunk,
            global_indices,
        ) = build_compared_position_batch(
            init_pos_list=chunk,
            prey_num=prey_num,
            max_t=max_t,
            random_seed=random_seed,
            chunk_start=chunk_start,
        )

        if len(start_indices) == 0:
            continue

        pred_rollout = compared_gym_batched(
            model_variables=model_variables,
            model=model,
            config_dict=config_dict,
            compared_test=cp_type,
            compared_position_batch=compared_position_batch,
            global_indices=global_indices,
            random_seed=random_seed,
            timestep=max_t,
        )

        for local_idx, episode_array in enumerate(valid_chunk):
            sample_idx = int(global_indices[local_idx])
            start_idx = int(start_indices[local_idx])

            for t_step in t_range:
                pred_state = np.asarray(pred_rollout[local_idx, t_step - 1], dtype=np.float32)
                actual_state = extract_actual_state_at_t(
                    episode_array=episode_array,
                    start_idx=start_idx,
                    t_step=t_step,
                    prey_num=prey_num,
                )

                records.append(
                    {
                        "source": source_type,
                        "sample_idx": sample_idx,
                        "start_idx": start_idx,
                        "time_num": int(t_step),
                        "prey_num": prey_num,
                        "pred_state": pred_state,
                        "actual_state": actual_state,
                        "pred_x": float(pred_state[0]),
                        "pred_y": float(pred_state[1]),
                        "actual_x": float(actual_state[0]),
                        "actual_y": float(actual_state[1]),
                    }
                )

    return records


def build_prediction_rollout_df_batched(
    model_params: dict,
    model_config: dict,
    init_pos_list: Sequence[np.ndarray],
    source_type: str,
    *,
    cp_type: int = 2,
    prey_num: int = 1,
    t_range: range = range(1, 31),
    random_seed: int = 43,
    batch_size: int = 64,
) -> pd.DataFrame:
    records = gather_prediction_records_batched(
        model_params=model_params,
        model_config=model_config,
        init_pos_list=init_pos_list,
        source_type=source_type,
        cp_type=cp_type,
        prey_num=prey_num,
        t_range=t_range,
        random_seed=random_seed,
        batch_size=batch_size,
    )
    return pd.DataFrame(records)


def prediction_df_to_metric_input(df: pd.DataFrame) -> list[list[Any]]:
    """
    Convert prediction dataframe into the input format expected by
    build_prediction_metrics_df().

    Output format per row:
        [source, time_num, predicted_xy, actual_xy]
    """
    required_cols = {"source", "time_num", "pred_x", "pred_y", "actual_x", "actual_y"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    metric_input: list[list[Any]] = []

    for _, row in df.iterrows():
        metric_input.append(
            [
                row["source"],
                int(row["time_num"]),
                np.array([row["pred_x"], row["pred_y"]], dtype=float),
                np.array([row["actual_x"], row["actual_y"]], dtype=float),
            ]
        )

    return metric_input


# --------------------------------------------------
# Script entry point
# --------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect prediction rollout data for multiple models and conditions."
    )
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_cfg = load_yaml(args.config)
    cfg = PredictionConfig(**raw_cfg)

    output_root = Path(cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    init_pos_list = load_pickle(cfg.monkey_data_path)

    for model_name, model_dir in cfg.models.items():
        model_dir = Path(model_dir)
        model_params = load_pickle(model_dir / "runner_state.pickle")
        model_config = load_json(model_dir / "config.json")

        model_output_dir = output_root / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Running model: {model_name}")

        for cond_dict in cfg.conditions:
            condition = PredictionCondition(**cond_dict)
            t_range = range(condition.t_start, condition.t_end + 1)

            print(f"  Condition: {condition.name}")

            pred_df = build_prediction_rollout_df_batched(
                model_params=model_params,
                model_config=model_config,
                init_pos_list=init_pos_list,
                source_type=condition.source_type,
                cp_type=condition.cp_type,
                prey_num=condition.prey_num,
                t_range=t_range,
                random_seed=cfg.random_seed,
                batch_size=cfg.batch_size,
            )

            pred_df["agent_type"] = model_name
            pred_df["condition_name"] = condition.name

            out_path = model_output_dir / f"{condition.name}_prediction_rollout.parquet"
            save_parquet(out_path, pred_df)

            print(
                f"  Saved {out_path.name} "
                f"(rows={len(pred_df):,}, cols={len(pred_df.columns)})"
            )

    print(f"Saved prediction outputs to: {output_root}")


if __name__ == "__main__":
    main()