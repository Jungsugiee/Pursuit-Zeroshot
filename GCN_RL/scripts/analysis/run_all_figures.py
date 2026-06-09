from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

from scripts.evaluation.pipeline.common.io_utils import load_yaml


VALID_STEPS = {"make", "plot", "stats"}


# --------------------------------------------------
# CLI
# --------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run configured figure pipelines (make / plot / stats) from YAML."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    return parser.parse_args()


# --------------------------------------------------
# Config
# --------------------------------------------------

def get_required(d: dict[str, Any], key: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing required config key: {key}")
    return d[key]


def validate_figure_config(figures_cfg: dict[str, Any]) -> None:
    if not figures_cfg:
        raise ValueError("No figure configuration found under 'figures'.")

    for figure_name, cfg in figures_cfg.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"Figure config for '{figure_name}' must be a dictionary.")

        enabled = cfg.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"'enabled' for '{figure_name}' must be boolean.")

        steps = cfg.get("steps", ["make", "plot", "stats"])
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"'steps' for '{figure_name}' must be a non-empty list.")

        invalid_steps = [step for step in steps if step not in VALID_STEPS]
        if invalid_steps:
            raise ValueError(
                f"Invalid steps for '{figure_name}': {invalid_steps}. "
                f"Expected subset of {sorted(VALID_STEPS)}"
            )

        if "make" in steps:
            get_required(cfg, "data_root")
            get_required(cfg, "panel_dir")

        if "plot" in steps:
            get_required(cfg, "panel_root")
            get_required(cfg, "figure_dir")

        if "stats" in steps:
            get_required(cfg, "panel_root")
            get_required(cfg, "stat_path")


# --------------------------------------------------
# Dynamic loader
# --------------------------------------------------

def load_figure_modules(figure_name: str):
    """
    Dynamically import:
      scripts.analysis.<figure_name>.make_figure_data
      scripts.analysis.<figure_name>.plot_figure
      scripts.analysis.<figure_name>.stats_figure

    Each module must expose a `run(...)` function.
    """
    base_module = f"scripts.analysis.{figure_name}"

    make_module = importlib.import_module(f"{base_module}.make_figure_data")
    plot_module = importlib.import_module(f"{base_module}.plot_figure")
    stats_module = importlib.import_module(f"{base_module}.stats_figure")

    if not hasattr(make_module, "run"):
        raise AttributeError(f"{base_module}.make_figure_data must define run(...)")
    if not hasattr(plot_module, "run"):
        raise AttributeError(f"{base_module}.plot_figure must define run(...)")
    if not hasattr(stats_module, "run"):
        raise AttributeError(f"{base_module}.stats_figure must define run(...)")

    return make_module.run, plot_module.run, stats_module.run


# --------------------------------------------------
# Runner
# --------------------------------------------------

def ensure_parent_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path_str: str) -> None:
    Path(path_str).mkdir(parents=True, exist_ok=True)


def run_one_figure(figure_name: str, cfg: dict[str, Any]) -> None:
    enabled = cfg.get("enabled", True)
    if not enabled:
        print(f"[Skip] {figure_name} is disabled.")
        return

    steps: list[str] = cfg.get("steps", ["make", "plot", "stats"])
    make_run, plot_run, stats_run = load_figure_modules(figure_name)

    print(f"===== Running {figure_name} =====")
    print(f"Steps: {steps}")

    if "make" in steps:
        data_root = str(get_required(cfg, "data_root"))
        panel_dir = str(get_required(cfg, "panel_dir"))
        monkey_dir = cfg.get("monkey_dir", None)
        ensure_dir(panel_dir)

        print(f"[{figure_name}] make...")
        make_kwargs = {
            'data_root':data_root,
            'output_dir':panel_dir,
        }
        if monkey_dir is not None: 
            make_kwargs["monkey_dir"] = str(monkey_dir)
        make_run(**make_kwargs)
    if "plot" in steps:
        panel_root = str(get_required(cfg, "panel_root"))
        figure_dir = str(get_required(cfg, "figure_dir"))
        ensure_dir(figure_dir)

        print(f"[{figure_name}] plot...")
        plot_run(
            data_root=panel_root,
            output_path=figure_dir,
        )

    if "stats" in steps:
        panel_root = str(get_required(cfg, "panel_root"))
        stat_path = str(get_required(cfg, "stat_path"))
        ensure_parent_dir(stat_path)

        print(f"[{figure_name}] stats...")
        stats_run(
            data_root=panel_root,
            save_path=stat_path,
        )

    print(f"===== Completed {figure_name} =====\n")


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    figures_cfg = get_required(config, "figures")
    validate_figure_config(figures_cfg)

    print("========== Figure Pipeline ==========")
    print(f"Config path: {Path(args.config).resolve()}")
    print(f"Configured figures: {list(figures_cfg.keys())}")
    print("=====================================")

    for figure_name, figure_cfg in figures_cfg.items():
        run_one_figure(figure_name, figure_cfg)

    print("All configured figure pipelines completed successfully.")


if __name__ == "__main__":
    main()