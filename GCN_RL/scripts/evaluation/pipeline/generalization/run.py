"""
Run the full generalization preprocessing pipeline.

This script executes two preprocessing stages in order:

1. Build a merged multi-model episode summary dataframe
2. Build figure-ready generalization datasets
Example:
python -m scripts.evaluation.pipeline.generalization.run_generalization \
    --config config/preprocess/generalization.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from scripts.evaluation.pipeline.common.io_utils import load_yaml, get_required, parse_args
from .make_episode_summary import run_model_aggregation_pipeline
from .make_figure_data import run_make_figure_data

VALID_STAGES = {"summary", "figure", "all"}


# --------------------------------------------------
# Config Parsing / Validation
# --------------------------------------------------

def ensure_parent_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path_str: str) -> None:
    Path(path_str).mkdir(parents=True, exist_ok=True)


def figure_output_exists(output_dir: str) -> bool:
    out_dir = Path(output_dir)
    return out_dir.exists() and any(out_dir.iterdir())

# --------------------------------------------------
# BUILD
# --------------------------------------------------

def build_summary(
    *,
    base_dir: str,
    summary_output_prefix: str,
    model_folder_map: dict[str, str],
    skip_if_exists: bool,
) -> Path:
    summary_parquet_path = Path(f"{summary_output_prefix}.parquet")

    if skip_if_exists and summary_parquet_path.exists():
        print(f"[Skip] Summary already exists: {summary_parquet_path}")
        return summary_parquet_path

    ensure_parent_dir(summary_output_prefix)

    print("[1/2] Building merged episode summaries...")
    merged_df = run_model_aggregation_pipeline(
        base_dir=base_dir,
        output_prefix=summary_output_prefix,
        model_folder_map=model_folder_map,
    )

    print(f"Summary output path: {summary_parquet_path}")
    print(f"Merged dataframe shape: {merged_df.shape}")

    return summary_parquet_path


def build_figure_data(
    *,
    summary_parquet_path: Path,
    figure_output_dir: str,
    figure_configs: dict[str, dict[str, list[str]]],
    skip_if_exists: bool,
    require_non_empty_summary: bool,
) -> None:
    if not summary_parquet_path.exists():
        raise FileNotFoundError(
            f"Summary parquet not found for figure generation: {summary_parquet_path}"
        )

    if skip_if_exists and figure_output_exists(figure_output_dir):
        print(f"[Skip] Figure output already exists and is non-empty: {figure_output_dir}")
        return

    ensure_dir(figure_output_dir)

    if require_non_empty_summary:
        import pandas as pd

        merged_df = pd.read_parquet(summary_parquet_path)
        print(f"Loaded summary parquet shape: {merged_df.shape}")

        if merged_df.empty:
            print("[Warning] The merged summary dataframe is empty. Figure data generation will be skipped.")
            return

    print("[2/2] Building figure-ready datasets...")
    run_make_figure_data(
        merged_summary_path=str(summary_parquet_path),
        output_dir=figure_output_dir,
        figure_configs=figure_configs,
    )

    print(f"Figure-ready outputs saved under: {figure_output_dir}")

# --------------------------------------------------
# CLI
# --------------------------------------------------

def main() -> None:
    args = parse_args("Run the full generalization preprocessing pipeline from a YAML config.")
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)

    stage = config.get("stage", "all")
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage: {stage}. Expected one of: {sorted(VALID_STAGES)}")

    paths_cfg = get_required(config, "paths")
    options_cfg = config.get("options", {})
    summary_cfg = get_required(config, "summary")
    figure_data_cfg = get_required(config, "figure_data")

    base_dir = str(Path(get_required(paths_cfg, "base_dir")).resolve())
    summary_output_prefix = str(Path(get_required(paths_cfg, "summary_output_prefix")).resolve())
    figure_output_dir = str(Path(get_required(paths_cfg, "figure_output_dir")).resolve())

    model_folder_map = get_required(summary_cfg, "model_folder_map")
    figure_configs = get_required(figure_data_cfg, "figures")

    skip_if_summary_exists = bool(options_cfg.get("skip_if_summary_exists", False))
    skip_if_figure_exists = bool(options_cfg.get("skip_if_figure_exists", False))
    require_non_empty_summary = bool(options_cfg.get("require_non_empty_summary", True))

    print("========== Generalization Pipeline ==========")
    print(f"Config path: {config_path}")
    print(f"Stage: {stage}")
    print(f"Base dir: {base_dir}")
    print(f"Summary output prefix: {summary_output_prefix}")
    print(f"Figure output dir: {figure_output_dir}")
    print(f"Models: {list(model_folder_map.keys())}")
    print(f"Figures: {list(figure_configs.keys())}")
    print("============================================")

    summary_parquet_path = Path(f"{summary_output_prefix}.parquet")

    if stage == "summary":
        build_summary(
            base_dir=base_dir,
            summary_output_prefix=summary_output_prefix,
            model_folder_map=model_folder_map,
            skip_if_exists=skip_if_summary_exists,
        )

    elif stage == "figure":
        build_figure_data(
            summary_parquet_path=summary_parquet_path,
            figure_output_dir=figure_output_dir,
            figure_configs=figure_configs,
            skip_if_exists=skip_if_figure_exists,
            require_non_empty_summary=require_non_empty_summary,
        )

    elif stage == "all":
        summary_parquet_path = build_summary(
            base_dir=base_dir,
            summary_output_prefix=summary_output_prefix,
            model_folder_map=model_folder_map,
            skip_if_exists=skip_if_summary_exists,
        )

        build_figure_data(
            summary_parquet_path=summary_parquet_path,
            figure_output_dir=figure_output_dir,
            figure_configs=figure_configs,
            skip_if_exists=skip_if_figure_exists,
            require_non_empty_summary=require_non_empty_summary,
        )

    print("Generalization preprocessing pipeline completed successfully.")


if __name__ == "__main__":
    main()