from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from scripts.evaluation.pipeline.prediction.collect_prediction_parallel import (
    build_prediction_rollout_df_batched,
    load_json,
    load_pickle,
    save_parquet,
)
from scripts.evaluation.pipeline.prediction.make_prediction_metrics import process_all_predictions
from scripts.evaluation.pipeline.prediction.utils.monkey_sampling import load_and_sample_monkey_tasks
from scripts.evaluation.pipeline.common.io_utils import load_yaml, parse_args

# --------------------------------------------------
# Config
# --------------------------------------------------

@dataclass
class PredictionCondition:
    name: str
    prey_num: int
    source_type: str
    monkey_task_key: str
    cp_type: int = 2
    t_start: int = 1
    t_end: int = 30


@dataclass
class PredictionConfig:
    output_root: str
    monkey_data_dir: str
    models: Dict[str, str]
    conditions: List[Dict[str, Any]]
    random_seed: int = 44
    sample_size: int = 100
    batch_size: int = 64
    # Optional renaming used in the final metrics dataframe
    agent_rename_map: Optional[Dict[str, str]] = None


# --------------------------------------------------
# I/O
# --------------------------------------------------

def save_metrics_outputs(df: pd.DataFrame, output_prefix: str | Path) -> None:
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(f"{output_prefix}.parquet", index=False)
    df.to_csv(f"{output_prefix}.csv", index=False)


# --------------------------------------------------
# Collection
# --------------------------------------------------

def collect_all_prediction_rollouts(cfg: PredictionConfig) -> None:
    """
    Run monkey sampling and prediction rollout collection for all models
    and all configured conditions.
    """
    output_root = Path(cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    with open(output_root / "prediction_config_used.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "output_root": cfg.output_root,
                "monkey_data_dir": cfg.monkey_data_dir,
                "models": cfg.models,
                "conditions": cfg.conditions,
                "random_seed": cfg.random_seed,
                "sample_size": cfg.sample_size,
                "agent_rename_map": cfg.agent_rename_map,
            },
            f,
            indent=2,
        )

    # --------------------------------------------------
    # 1. Load and sample monkey trajectories once
    # --------------------------------------------------
    prey10_h, prey11_h, prey10_k, prey11_k = load_and_sample_monkey_tasks(
        cfg.monkey_data_dir,
        sample_size=cfg.sample_size,
        return_mode=2,
        seed=cfg.random_seed,
    )

    monkey_sample_map = {
        "h_prey10": prey10_h,
        "h_prey11": prey11_h,
        "k_prey10": prey10_k,
        "k_prey11": prey11_k,
    }

    # --------------------------------------------------
    # 2. Loop over models and conditions
    # --------------------------------------------------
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

            if condition.monkey_task_key == "prey10":
                h_samples = monkey_sample_map["h_prey10"]
                k_samples = monkey_sample_map["k_prey10"]
            elif condition.monkey_task_key == "prey11":
                h_samples = monkey_sample_map["h_prey11"]
                k_samples = monkey_sample_map["k_prey11"]
            else:
                raise ValueError(
                    f"Unknown monkey_task_key: {condition.monkey_task_key}"
                )

            print(f"  Condition: {condition.name}")

            h_df = build_prediction_rollout_df_batched(
                model_params=model_params,
                model_config=model_config,
                init_pos_list=h_samples,
                source_type=f"H-{condition.source_type}",
                cp_type=condition.cp_type,
                prey_num=condition.prey_num,
                t_range=t_range,
                random_seed=cfg.random_seed,
                batch_size=cfg.batch_size
            )

            k_df = build_prediction_rollout_df_batched(
                model_params=model_params,
                model_config=model_config,
                init_pos_list=k_samples,
                source_type=f"K-{condition.source_type}",
                cp_type=condition.cp_type,
                prey_num=condition.prey_num,
                t_range=t_range,
                random_seed=cfg.random_seed,
                batch_size=cfg.batch_size
            )

            pred_df = pd.concat([h_df, k_df], ignore_index=True)
            pred_df["agent_type"] = model_name
            pred_df["condition_name"] = condition.name

            out_path = model_output_dir / f"{condition.name}_prediction_rollout.parquet"
            save_parquet(out_path, pred_df)

            print(
                f"  Saved {out_path.name} "
                f"(rows={len(pred_df):,}, cols={len(pred_df.columns)})"
            )


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def build_and_save_prediction_metrics(cfg: PredictionConfig) -> pd.DataFrame:
    """
    Build one combined prediction metrics dataframe across all models.
    """
    model_mapping = {model_name: model_name for model_name in cfg.models.keys()}

    metrics_df = process_all_predictions(
        prediction_root=cfg.output_root,
        model_mapping=model_mapping,
        agent_rename_map=cfg.agent_rename_map,
    )

    if metrics_df.empty:
        print("[Warning] Prediction metrics dataframe is empty.")
        return metrics_df

    save_metrics_outputs(
        metrics_df,
        Path(cfg.output_root) / "prediction_metrics" / "all_prediction_metrics",
    )

    print(
        f"Saved prediction metrics "
        f"(rows={len(metrics_df):,}, cols={len(metrics_df.columns)})"
    )
    return metrics_df


# --------------------------------------------------
# Main
# --------------------------------------------------

def main() -> None:
    args = parse_args("Run the full prediction evaluation pipeline.")
    raw_cfg = load_yaml(args.config)
    cfg = PredictionConfig(**raw_cfg)

    print("[1/2] Collecting prediction rollouts...")
    collect_all_prediction_rollouts(cfg)

    print("[2/2] Building prediction metrics...")
    build_and_save_prediction_metrics(cfg)

    print("Prediction pipeline completed successfully.")


if __name__ == "__main__":
    main()