from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import yaml

from src.env.env import GymForager
from src.env.wrappers import ClipAction2Dim
from src.model.policy import GCNRNNActorCritic


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

@dataclass
class TestCondition:
    name: str
    prey_num: int
    obs_type: str
    friction: float
    task_type: str
    x_pixels: int
    y_pixels: int
    prey_slowest_speed: int


@dataclass
class TestConfig:
    model_dir: str
    output_dir: str
    num_seeds: int = 30
    num_trials_per_seed: int = 50
    max_steps_per_episode: int = 500
    action_mode: str = "sample"   # "sample" or "mean"
    conditions: List[Dict[str, Any]] | None = None


# ---------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------

def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_variables(model_params: dict) -> dict:
    if isinstance(model_params, dict) and "params" in model_params:
        return model_params
    return {"params": model_params}


def save_parquet(path: str | Path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

def build_model_from_config(config_dict: Dict[str, Any]) -> GCNRNNActorCritic:
    return GCNRNNActorCritic(
        num_actions=2,
        node_out=config_dict["node_out"],
        rnn_hidden_dim=config_dict["rnn_hidden_dim"],
        rnn_num_layers=config_dict["rnn_num_layers"],
        head_hidden_dim=config_dict["head_hidden_dim"],
        attn_activation=config_dict.get("attn_activation"),
        evaluation=True,
        num_heads=config_dict.get("num_heads", 1),
        graph_type=config_dict.get("graph_type"),
        init_weight_scale=config_dict.get("init_weight_scale", 3.0),
        temperature=config_dict.get("temperature", 1.0),
        task_type=config_dict.get("task_type"),
        swap_two_prey_edges=config_dict.get("swap_two_prey_edges"),
    )


# ---------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------

def make_env_and_fns(condition: TestCondition):
    env = GymForager(
        prey_num=condition.prey_num,
        obs_type_key=condition.obs_type,
        friction=condition.friction,
        task_type=condition.task_type,
        x_pixels=condition.x_pixels,
        y_pixels=condition.y_pixels,
        prey_slowest_speed=condition.prey_slowest_speed,
    )
    env_params = env.default_params
    env = ClipAction2Dim(env)

    reset_batched = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    step_batched = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    return env, env_params, reset_batched, step_batched


# ---------------------------------------------------------------------
# Trajectory row builder
# ---------------------------------------------------------------------

def pad_preys_to_five(preys: np.ndarray) -> np.ndarray:
    preys = np.asarray(preys)
    if preys.ndim != 3:
        raise ValueError(f"Expected preys with shape [B, N, F], got {preys.shape}")

    batch_size, num_preys, feat_dim = preys.shape
    if num_preys > 5:
        raise ValueError(f"Expected at most 5 prey, got {num_preys}")

    padded = np.zeros((batch_size, 5, feat_dim), dtype=preys.dtype)
    padded[:, :num_preys, :] = preys
    return padded


def build_traj_rows(
    env_state,
    modified_adj_matrix: jax.Array,
    target_rank: jax.Array | None,
    adj_input: jax.Array | None,
    config_dict: Dict[str, Any],
) -> np.ndarray:
    preys = pad_preys_to_five(env_state.preys)
    batch_size = preys.shape[0]

    agent_x = np.asarray(env_state.pos_x)
    agent_y = np.asarray(env_state.pos_y)

    prey_x = np.asarray(preys[:, :, 1])
    prey_y = np.asarray(preys[:, :, 0])
    prey_value = np.asarray(preys[:, :, 2])
    prey_idx = np.asarray(preys[:, :, 3]).astype(int)

    modified_adj_np = np.asarray(modified_adj_matrix)

    prey_attn = np.zeros((batch_size, 5), dtype=np.float32)
    for b in range(batch_size):
        for k in range(5):
            idx = prey_idx[b, k]
            if idx <= 0:
                prey_attn[b, k] = 0.0
            elif config_dict["graph_type"] == "withoutGCN":
                prey_attn[b, k] = modified_adj_np[b, idx].item()
            else:
                prey_attn[b, k] = modified_adj_np[b, 0, idx].item()

    prey_s_attn = np.zeros((batch_size, 5), dtype=np.float32)

    if config_dict["attn_activation"] == "parallel_softmax" or config_dict["graph_type"] == "withoutGCN":
        target_rank_np = np.asarray(target_rank)
        attn_idx = -1 if target_rank_np.shape[1] == 5 else 0
        target = np.argmax(target_rank_np, axis=1) + 1

        for b in range(batch_size):
            for k in range(5):
                idx = prey_idx[b, k]
                if idx <= 0:
                    prey_s_attn[b, k] = 0.0
                else:
                    mapped_idx = idx + attn_idx
                    if 0 <= mapped_idx < target_rank_np.shape[1]:
                        prey_s_attn[b, k] = target_rank_np[b, mapped_idx].item()

    else:
        adj_input_np = np.asarray(adj_input)
        target = np.asarray(target_rank).squeeze()
        target = np.atleast_1d(target)

        for b in range(batch_size):
            for k in range(5):
                idx = prey_idx[b, k]
                if idx <= 0:
                    prey_s_attn[b, k] = 0.0
                elif idx < adj_input_np.shape[1]:
                    prey_s_attn[b, k] = float(adj_input_np[b, idx])

    rows = []
    for b in range(batch_size):
        rows.append([
            agent_x[b], agent_y[b],

            prey_x[b, 0], prey_y[b, 0], prey_value[b, 0], prey_idx[b, 0],
            prey_x[b, 1], prey_y[b, 1], prey_value[b, 1], prey_idx[b, 1],
            prey_x[b, 2], prey_y[b, 2], prey_value[b, 2], prey_idx[b, 2],
            prey_x[b, 3], prey_y[b, 3], prey_value[b, 3], prey_idx[b, 3],
            prey_x[b, 4], prey_y[b, 4], prey_value[b, 4], prey_idx[b, 4],

            target[b],

            prey_attn[b, 0], prey_attn[b, 1], prey_attn[b, 2], prey_attn[b, 3], prey_attn[b, 4],
            prey_s_attn[b, 0], prey_s_attn[b, 1], prey_s_attn[b, 2], prey_s_attn[b, 3], prey_s_attn[b, 4],
        ])

    return np.asarray(rows, dtype=object)


# ---------------------------------------------------------------------
# Step row converter
# ---------------------------------------------------------------------

def traj_row_to_step_dict(
    traj_row: np.ndarray,
    *,
    condition_name: str,
    condition_idx: int,
    seed: int,
    trial_idx: int,
    step_idx: int,
    reward: float,
    done: bool,
) -> Dict[str, Any]:
    return {
        "condition_name": condition_name,
        "condition_idx": int(condition_idx),
        "seed": int(seed),
        "trial_idx": int(trial_idx),
        "step_idx": int(step_idx),
        "reward": float(reward),
        "done": bool(done),

        "agent_x": float(traj_row[0]),
        "agent_y": float(traj_row[1]),

        "prey1_x": float(traj_row[2]),
        "prey1_y": float(traj_row[3]),
        "prey1_value": float(traj_row[4]),
        "prey1_idx": int(traj_row[5]),

        "prey2_x": float(traj_row[6]),
        "prey2_y": float(traj_row[7]),
        "prey2_value": float(traj_row[8]),
        "prey2_idx": int(traj_row[9]),

        "prey3_x": float(traj_row[10]),
        "prey3_y": float(traj_row[11]),
        "prey3_value": float(traj_row[12]),
        "prey3_idx": int(traj_row[13]),

        "prey4_x": float(traj_row[14]),
        "prey4_y": float(traj_row[15]),
        "prey4_value": float(traj_row[16]),
        "prey4_idx": int(traj_row[17]),

        "prey5_x": float(traj_row[18]),
        "prey5_y": float(traj_row[19]),
        "prey5_value": float(traj_row[20]),
        "prey5_idx": int(traj_row[21]),

        "target": int(traj_row[22].item()),

        "prey1_attn": float(traj_row[23]),
        "prey2_attn": float(traj_row[24]),
        "prey3_attn": float(traj_row[25]),
        "prey4_attn": float(traj_row[26]),
        "prey5_attn": float(traj_row[27]),

        "prey1_s_attn": float(traj_row[28]),
        "prey2_s_attn": float(traj_row[29]),
        "prey3_s_attn": float(traj_row[30]),
        "prey4_s_attn": float(traj_row[31]),
        "prey5_s_attn": float(traj_row[32]),
    }


# ---------------------------------------------------------------------
# Collect one seed with batch=50
# ---------------------------------------------------------------------

def collect_one_seed_batched(
    *,
    seed: int,
    condition_idx: int,
    condition_name: str,
    model: GCNRNNActorCritic,
    model_variables: dict,
    model_config: Dict[str, Any],
    reset_batched,
    step_batched,
    env_params,
    num_trials: int,
    max_steps: int,
    action_mode: str,
) -> List[Dict[str, Any]]:
    base_key = jax.random.PRNGKey(seed)
    cond_key = jax.random.fold_in(base_key, condition_idx)

    reset_keys = jax.random.split(cond_key, num_trials)
    observation, env_state = reset_batched(reset_keys, env_params)
    hidden = model.initialize_carry(num_trials)

    done_mask = np.zeros((num_trials,), dtype=bool)
    step_counts = np.zeros((num_trials,), dtype=np.int32)
    step_rows: List[Dict[str, Any]] = []

    @jax.jit
    def apply_batched(variables, observation, hidden, key):
        dist, value, hidden, aux = model.apply(
            variables,
            {
                "observation": observation[:, None, ...],
            },
            hidden,
            key=key,
        )
        return dist, value, hidden, aux

    rng = jax.random.fold_in(cond_key, 99991)

    for _ in range(max_steps):
        if np.all(done_mask):
            break

        rng, apply_key, sample_key, step_key = jax.random.split(rng, 4)

        dist, _, hidden, aux = apply_batched(
            model_variables,
            observation,
            hidden,
            apply_key,
        )

        if action_mode == "mean":
            action = dist.mean()
        elif action_mode == "sample":
            action, _ = dist.sample_and_log_prob(seed=sample_key)
            if action.ndim == 3 and action.shape[1] == 1:
                action = action.squeeze(1)
        else:
            raise ValueError(f"Unknown action_mode: {action_mode}")

        step_keys = jax.random.split(step_key, num_trials)
        observation, env_state, reward, done, info = step_batched(
            step_keys,
            env_state,
            action,
            env_params,
        )

        reward_np = np.asarray(reward)
        done_np = np.asarray(done)

        target_rank = aux.get("target_rank", None)
        adj_input = aux.get("adj_input", None)
        modified_adj_matrix = aux["modified_adj_matrix"]

        traj_rows = build_traj_rows(
            env_state=env_state,
            modified_adj_matrix=modified_adj_matrix,
            target_rank=target_rank,
            adj_input=adj_input,
            config_dict=model_config,
        )

        for i in range(num_trials):
            if done_mask[i]:
                continue

            step_rows.append(
                traj_row_to_step_dict(
                    traj_row=traj_rows[i],
                    condition_name=condition_name,
                    condition_idx=condition_idx,
                    seed=seed,
                    trial_idx=i,
                    step_idx=int(step_counts[i]),
                    reward=float(reward_np[i]),
                    done=bool(done_np[i]),
                )
            )

            if done_np[i]:
                done_mask[i] = True
            else:
                step_counts[i] += 1

    unfinished = int(np.sum(~done_mask))
    if unfinished > 0:
        print(
            f"[Warning] condition={condition_name}, seed={seed}: "
            f"{unfinished}/{num_trials} trials did not finish within max_steps={max_steps}"
        )

    return step_rows


# ---------------------------------------------------------------------
# Run one condition
# ---------------------------------------------------------------------

def run_condition_batched(
    condition: TestCondition,
    condition_idx: int,
    model: GCNRNNActorCritic,
    model_variables: dict,
    model_config: Dict[str, Any],
    cfg: TestConfig,
) -> pd.DataFrame:
    _, env_params, reset_batched, step_batched = make_env_and_fns(condition)

    all_rows: List[Dict[str, Any]] = []

    for seed in range(cfg.num_seeds):
        seed_rows = collect_one_seed_batched(
            seed=seed,
            condition_idx=condition_idx,
            condition_name=condition.name,
            model=model,
            model_variables=model_variables,
            model_config=model_config,
            reset_batched=reset_batched,
            step_batched=step_batched,
            env_params=env_params,
            num_trials=cfg.num_trials_per_seed,
            max_steps=cfg.max_steps_per_episode,
            action_mode=cfg.action_mode,
        )
        all_rows.extend(seed_rows)

    df = pd.DataFrame(all_rows)

    float_cols = [
        "reward",
        "agent_x", "agent_y",
        "prey1_x", "prey1_y", "prey1_value",
        "prey2_x", "prey2_y", "prey2_value",
        "prey3_x", "prey3_y", "prey3_value",
        "prey4_x", "prey4_y", "prey4_value",
        "prey5_x", "prey5_y", "prey5_value",
        "prey1_attn", "prey2_attn", "prey3_attn", "prey4_attn", "prey5_attn",
        "prey1_s_attn", "prey2_s_attn", "prey3_s_attn", "prey4_s_attn", "prey5_s_attn",
    ]
    int_cols = [
        "condition_idx", "seed", "trial_idx", "step_idx",
        "prey1_idx", "prey2_idx", "prey3_idx", "prey4_idx", "prey5_idx",
        "target",
    ]

    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(np.float32)

    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(np.int32)

    if "done" in df.columns:
        df["done"] = df["done"].astype(bool)

    return df


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    raw_cfg = load_yaml(args.config)
    cfg = TestConfig(**raw_cfg)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_params = load_pickle(Path(cfg.model_dir) / "runner_state.pickle")
    model_config = load_json(Path(cfg.model_dir) / "config.json")

    model = build_model_from_config(model_config)
    model_variables = ensure_variables(model_params)

    with open(output_dir / "test_config_used.json", "w", encoding="utf-8") as f:
        json.dump(raw_cfg, f, indent=2)

    for cond_idx, cond_dict in enumerate(cfg.conditions):
        condition = TestCondition(**cond_dict)
        print(f"Running condition: {condition.name}")

        cond_df = run_condition_batched(
            condition=condition,
            condition_idx=cond_idx,
            model=model,
            model_variables=model_variables,
            model_config=model_config,
            cfg=cfg,
        )

        out_path = output_dir / f"{condition.name}_test_rollouts.parquet"
        save_parquet(out_path, cond_df)

        print(
            f"Saved {out_path.name} "
            f"(rows={len(cond_df):,}, cols={len(cond_df.columns)})"
        )

    print(f"Saved condition-wise parquet outputs to: {output_dir}")


if __name__ == "__main__":
    main()