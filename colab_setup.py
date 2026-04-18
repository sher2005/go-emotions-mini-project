from __future__ import annotations

import argparse
import gc
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DRIVE_OUTPUT_DIR = Path("/content/drive/MyDrive/goemotions_runs")
DEFAULT_LOCAL_OUTPUT_DIR = Path("/content/goemotions_runs")
DEFAULT_ONE_SEED = [13]
DEFAULT_THREE_SEEDS = [13, 21, 42]
ABLATION_EXPERIMENTS = [
    ("baseline", "bert_base_baseline"),
    ("CB only", "bert_cb_only"),
    ("LAA only", "bert_laa_only"),
    ("LAA + CB", "proposed_laa_cb"),
]


def section(title: str) -> None:
    print(f"\n{'=' * 20} {title} {'=' * 20}")


def in_colab() -> bool:
    try:
        import google.colab  # type: ignore

        return True
    except ImportError:
        return False


def ensure_repo_root() -> Path:
    os.chdir(REPO_ROOT)
    return REPO_ROOT


def run_streaming(command: list[str], cwd: Path | None = None) -> tuple[int, str]:
    process = subprocess.Popen(
        command,
        cwd=str(cwd or REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        lines.append(line)

    process.wait()
    return process.returncode, "".join(lines)


def install_requirements() -> None:
    section("Setup")
    ensure_repo_root()
    requirements_path = REPO_ROOT / "requirements.txt"
    command = [sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements_path)]
    subprocess.run(command, check=True, cwd=str(REPO_ROOT))
    print("Dependencies installed from requirements.txt")


def print_device_info() -> None:
    section("Device Info")
    import torch

    print(f"Python: {sys.version.split()[0]}")
    print(f"Torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
        try:
            subprocess.run(["nvidia-smi"], check=False, cwd=str(REPO_ROOT))
        except FileNotFoundError:
            pass
    else:
        print("GPU unavailable. Training and evaluation will fall back to CPU automatically.")


def resolve_user_path(path_value: str, base_dir: Path) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


def format_path_for_display(path: Path) -> str:
    if in_colab() or str(path).startswith("/content"):
        return str(path)
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return path.name or str(path)


def format_path_for_command(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def resolve_output_root(enable_drive: bool, custom_output_dir: str | None) -> Path:
    section("Drive")

    if enable_drive and in_colab():
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive", force_remount=False)
        print("Google Drive mounted.")

    if custom_output_dir is not None:
        output_root = resolve_user_path(custom_output_dir, REPO_ROOT)
    elif enable_drive and in_colab():
        output_root = DEFAULT_DRIVE_OUTPUT_DIR
    elif in_colab():
        output_root = DEFAULT_LOCAL_OUTPUT_DIR
    else:
        output_root = REPO_ROOT / "colab_runs"

    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Output root: {format_path_for_display(output_root)}")
    return output_root


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    import yaml

    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_yaml_config(config: dict[str, Any], config_path: Path) -> None:
    import yaml

    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def build_runtime_config(
    output_root: Path,
    run_name: str,
    batch_size: int | None = None,
    seeds: list[int] | None = None,
    extra_overrides: dict[str, Any] | None = None,
) -> Path:
    config = load_yaml_config(REPO_ROOT / "config.yaml")
    config["output_dir"] = str(output_root / run_name)
    if batch_size is not None:
        config["batch_size"] = batch_size
    if seeds is not None:
        config["seeds"] = seeds
        config["ablation_seeds"] = seeds
    if extra_overrides:
        config.update(extra_overrides)

    runtime_dir = REPO_ROOT / ".colab_runtime"
    runtime_path = runtime_dir / f"{run_name}.yaml"
    save_yaml_config(config, runtime_path)
    return runtime_path


def clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def is_cuda_oom(output: str) -> bool:
    lowered = output.lower()
    return "cuda out of memory" in lowered or "out of memory" in lowered


def run_with_auto_batch_size(
    base_command: list[str],
    config_path_builder,
    initial_batch_size: int,
    min_batch_size: int = 1,
) -> None:
    current_batch_size = initial_batch_size

    while True:
        runtime_config_path = config_path_builder(current_batch_size)
        command = base_command + ["--config", format_path_for_command(runtime_config_path)]
        print(f"Running: {' '.join(shlex.quote(part) for part in command)}")
        return_code, output = run_streaming(command, cwd=REPO_ROOT)
        if return_code == 0:
            print(f"Completed successfully with batch_size={current_batch_size}")
            return

        if not is_cuda_oom(output) or current_batch_size <= min_batch_size:
            raise RuntimeError(
                f"Command failed with return code {return_code}. "
                f"Last attempted batch_size={current_batch_size}."
            )

        next_batch_size = max(min_batch_size, current_batch_size // 2)
        if next_batch_size == current_batch_size:
            raise RuntimeError("CUDA OOM occurred and batch size can no longer be reduced.")

        print(
            f"CUDA OOM detected. Retrying with smaller batch size: "
            f"{current_batch_size} -> {next_batch_size}"
        )
        clear_cuda_cache()
        current_batch_size = next_batch_size


def load_json(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_ablation_results(ablation_output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for display_name, experiment_name in ABLATION_EXPERIMENTS:
        experiment_dir = ablation_output_dir / experiment_name
        metrics_paths = sorted(experiment_dir.glob("seed_*/test_metrics.json"))
        macro_scores: list[float] = []
        micro_scores: list[float] = []

        for metrics_path in metrics_paths:
            metrics = load_json(metrics_path)
            macro_value = metrics.get("macro_f1")
            micro_value = metrics.get("micro_f1")
            if isinstance(macro_value, (int, float)) and isinstance(micro_value, (int, float)):
                macro_scores.append(float(macro_value))
                micro_scores.append(float(micro_value))

        rows.append(
            {
                "model": display_name,
                "experiment_name": experiment_name,
                "seeds": len(macro_scores),
                "macro_f1_mean": mean(macro_scores) if macro_scores else None,
                "micro_f1_mean": mean(micro_scores) if micro_scores else None,
            }
        )

    return rows


def format_metric(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def print_ablation_comparison_table(rows: list[dict[str, Any]]) -> None:
    section("Ablation Summary")
    headers = ("Model", "Seeds", "Macro F1", "Micro F1")
    formatted_rows = [
        (
            str(row["model"]),
            str(row["seeds"]),
            format_metric(row["macro_f1_mean"]),
            format_metric(row["micro_f1_mean"]),
        )
        for row in rows
    ]

    widths = [len(header) for header in headers]
    for row in formatted_rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    header_line = " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    divider_line = "-+-".join("-" * width for width in widths)
    print(header_line)
    print(divider_line)
    for row in formatted_rows:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def prepare_environment(
    skip_install: bool,
    mount_drive: bool,
    output_dir: str | None,
) -> Path:
    ensure_repo_root()
    if not skip_install:
        install_requirements()
    else:
        section("Setup")
        print("Skipping dependency installation.")

    print_device_info()
    output_root = resolve_output_root(mount_drive, output_dir)

    section("Load Project")
    print("Running commands from the repository root.")
    print("Existing train.py, evaluate.py, and run_ablations.py scripts are used directly.")
    return output_root


def run_one_seed(output_root: Path) -> None:
    section("Train")
    base_config = load_yaml_config(REPO_ROOT / "config.yaml")
    initial_batch_size = int(base_config.get("batch_size", 16))

    def config_builder(batch_size: int) -> Path:
        return build_runtime_config(
            output_root=output_root,
            run_name="one_seed_run",
            batch_size=batch_size,
            seeds=DEFAULT_ONE_SEED,
        )

    run_with_auto_batch_size(
        base_command=[sys.executable, "train.py"],
        config_path_builder=config_builder,
        initial_batch_size=initial_batch_size,
    )


def run_three_seed(output_root: Path) -> None:
    section("Train")
    base_config = load_yaml_config(REPO_ROOT / "config.yaml")
    initial_batch_size = int(base_config.get("batch_size", 16))

    def config_builder(batch_size: int) -> Path:
        return build_runtime_config(
            output_root=output_root,
            run_name="three_seed_run",
            batch_size=batch_size,
            seeds=DEFAULT_THREE_SEEDS,
        )

    run_with_auto_batch_size(
        base_command=[sys.executable, "train.py"],
        config_path_builder=config_builder,
        initial_batch_size=initial_batch_size,
    )


def run_ablation(output_root: Path, seeds: list[int] | None) -> None:
    section("Train")
    base_config = load_yaml_config(REPO_ROOT / "config.yaml")
    initial_batch_size = int(base_config.get("batch_size", 16))
    ablation_seeds = seeds or base_config.get("ablation_seeds") or DEFAULT_THREE_SEEDS
    ablation_output_dir = output_root / "ablation_runs"

    def config_builder(batch_size: int) -> Path:
        return build_runtime_config(
            output_root=output_root,
            run_name="ablation_runtime",
            batch_size=batch_size,
            seeds=ablation_seeds,
        )

    run_with_auto_batch_size(
        base_command=[
            sys.executable,
            "run_ablations.py",
            "--output-dir",
            str(ablation_output_dir),
            "--seeds",
            *[str(seed) for seed in ablation_seeds],
        ],
        config_path_builder=config_builder,
        initial_batch_size=initial_batch_size,
    )

    rows = collect_ablation_results(ablation_output_dir)
    print_ablation_comparison_table(rows)


def run_evaluation(output_root: Path, checkpoint_path: str, batch_size: int | None) -> None:
    section("Evaluate")
    checkpoint = resolve_user_path(checkpoint_path, REPO_ROOT)
    if not checkpoint.exists():
        raise FileNotFoundError("Checkpoint not found.")

    base_config = load_yaml_config(REPO_ROOT / "config.yaml")
    runtime_config_path = build_runtime_config(
        output_root=output_root,
        run_name="evaluation_runtime",
        batch_size=batch_size or int(base_config.get("batch_size", 16)),
    )
    output_path = (
        output_root
        / "evaluations"
        / f"{checkpoint.parent.name}_{checkpoint.stem}_test_metrics.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "evaluate.py",
        "--config",
        format_path_for_command(runtime_config_path),
        "--checkpoint",
        format_path_for_command(checkpoint),
        "--split",
        "test",
        "--output-path",
        format_path_for_command(output_path),
    ]
    print(f"Running: {' '.join(shlex.quote(part) for part in command)}")
    return_code, _output = run_streaming(command, cwd=REPO_ROOT)
    if return_code != 0:
        raise RuntimeError(f"Evaluation failed with return code {return_code}")

    section("Save Results")
    print(f"Saved evaluation metrics to: {format_path_for_display(output_path)}")


def print_usage_examples() -> None:
    section("Commands")
    print("Install dependencies:")
    print("  python -m pip install -r requirements.txt")
    print("Prepare Colab environment:")
    print("  python colab_setup.py setup")
    print("Run a one-seed experiment:")
    print("  python colab_setup.py one-seed --skip-install")
    print("Run a three-seed experiment:")
    print("  python colab_setup.py three-seed --skip-install")
    print("Run ablations:")
    print("  python colab_setup.py ablation --skip-install")
    print("Evaluate a checkpoint:")
    print(
        "  python colab_setup.py evaluate "
        "--checkpoint /content/drive/MyDrive/goemotions_runs/one_seed_run/seed_13/best.pt "
        "--skip-install"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Google Colab helper for running the GoEmotions project end-to-end."
    )
    parser.add_argument(
        "mode",
        choices=["setup", "one-seed", "three-seed", "ablation", "evaluate"],
        help="Workflow step to run.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip pip installation. Useful after the first setup run.",
    )
    parser.add_argument(
        "--no-drive",
        action="store_true",
        help="Do not mount Google Drive. Save to local Colab storage instead.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for the Colab output root directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path for evaluation mode.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch-size override for evaluation mode.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional seed override for ablation mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = prepare_environment(
        skip_install=args.skip_install,
        mount_drive=not args.no_drive,
        output_dir=args.output_dir,
    )

    if args.mode == "setup":
        print_usage_examples()
        return
    if args.mode == "one-seed":
        run_one_seed(output_root)
        return
    if args.mode == "three-seed":
        run_three_seed(output_root)
        return
    if args.mode == "ablation":
        run_ablation(output_root, args.seeds)
        return
    if args.mode == "evaluate":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for evaluate mode.")
        run_evaluation(output_root, checkpoint_path=args.checkpoint, batch_size=args.batch_size)
        return


if __name__ == "__main__":
    main()
