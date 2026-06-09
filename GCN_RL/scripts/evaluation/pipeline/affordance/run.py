from __future__ import annotations


import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.evaluation.pipeline.common.io_utils import load_yaml, get_required, parse_args
from scripts.evaluation.pipeline.affordance.make_agent_affordance_data import run_agent_affordance_pipeline
from scripts.evaluation.pipeline.affordance.make_monkey_affordance_data import run_monkey_affordance_pipeline

# --------------------------------------------------
# Config
# --------------------------------------------------
VALID_STAGES = {"agent", "monkey", "all"}


@dataclass
class AffordanceConfig:
    stage: str
    agent_input_dir: str
    monkey_data_dir: str
    output_root: str
    agent_filtered_word: str = "2"
    agent_source_word: str = "model"
    save_config_copy: bool = True

# --------------------------------------------------
# Config Parsing / Validation
# --------------------------------------------------

def parse_affordance_config(raw_cfg: dict[str, Any]) -> AffordanceConfig:
    paths_cfg = get_required(raw_cfg, "paths")
    options_cfg = raw_cfg.get("options", {})
    agent_cfg = raw_cfg.get("agent", {})

    cfg = AffordanceConfig(
        stage=raw_cfg.get("stage", "all"),
        agent_input_dir=get_required(paths_cfg, "agent_input_dir"),
        monkey_data_dir=get_required(paths_cfg, "monkey_data_dir"),
        output_root=get_required(paths_cfg, "output_root"),
        agent_filtered_word=agent_cfg.get("filtered_word", "2"),
        agent_source_word=agent_cfg.get("source_word", "model"),
        save_config_copy=bool(options_cfg.get("save_config_copy", True)),
    )

    if cfg.stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage: {cfg.stage}. Expected one of {sorted(VALID_STAGES)}")

    return cfg


def validate_paths(cfg: AffordanceConfig) -> None:
    if cfg.stage in {"agent", "all"} and not Path(cfg.agent_input_dir).exists():
        raise FileNotFoundError(f"Agent input directory not found: {cfg.agent_input_dir}")

    if cfg.stage in {"monkey", "all"} and not Path(cfg.monkey_data_dir).exists():
        raise FileNotFoundError(f"Monkey data directory not found: {cfg.monkey_data_dir}")
    
# --------------------------------------------------
# I/O
# --------------------------------------------------

def save_config_copy(config: dict, output_root: str | Path) -> None:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    with open(output_root / "affordance_config_used.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


# --------------------------------------------------
# Runner
# --------------------------------------------------

def run_affordance_pipeline(
    cfg: AffordanceConfig,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    output_root = Path(cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    agent_processed_df = None
    monkey_processed_df = None

    if cfg.stage in {"agent", "all"}:
        agent_output_dir = output_root / "agent"
        print("[1/2] Running agent affordance preprocessing...")
        agent_processed_df = run_agent_affordance_pipeline(
            folder_path=cfg.agent_input_dir,
            output_dir=agent_output_dir,
            filtered_word=cfg.agent_filtered_word,
            source_word=cfg.agent_source_word,
        )
        print(
            f"Saved agent affordance outputs to: {agent_output_dir} "
            f"(rows={len(agent_processed_df):,}, cols={len(agent_processed_df.columns)})"
        )

    if cfg.stage in {"monkey", "all"}:
        monkey_output_dir = output_root / "monkey"
        print("[2/2] Running monkey affordance preprocessing...")
        monkey_processed_df = run_monkey_affordance_pipeline(
            monkey_data_dir=cfg.monkey_data_dir,
            output_dir=monkey_output_dir,
        )
        print(
            f"Saved monkey affordance outputs to: {monkey_output_dir} "
            f"(rows={len(monkey_processed_df):,}, cols={len(monkey_processed_df.columns)})"
        )

    return agent_processed_df, monkey_processed_df


# --------------------------------------------------
# CLI
# --------------------------------------------------



def main() -> None:
    args = parse_args("Run agent and monkey affordance preprocessing pipelines.")
    raw_cfg = load_yaml(args.config)
    cfg = parse_affordance_config(raw_cfg)

    validate_paths(cfg)

    print("========== Affordance Pipeline ==========")
    print(f"Stage: {cfg.stage}")
    print(f"Agent input dir: {cfg.agent_input_dir}")
    print(f"Monkey data dir: {cfg.monkey_data_dir}")
    print(f"Output root: {cfg.output_root}")
    print("========================================")

    if cfg.save_config_copy:
        save_config_copy(raw_cfg, cfg.output_root)

    run_affordance_pipeline(cfg)

    print("Affordance preprocessing completed successfully.")

if __name__ == "__main__":
    main()