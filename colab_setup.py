from __future__ import annotations

import argparse
import gc
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/goemotions_runs"
DEFAULT_LOCAL_OUTPUT_DIR = "/content/goemotions_runs"
DEFAULT_ONE_SEED = [13]
DEFAULT_THREE_SEEDS = [13, 21, 42]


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
    print(f"Working directory: {REPO_ROOT}")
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
        print("GPU unavailable. Training/evaluation will fall back to CPU automatically.")


def maybe_mount_drive(enable_drive: bool) -> Path:
    section("Drive")
    if enable_drive and in_colab():
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive", force_remount=False)
        output_root = Path(DEFAULT_DRIVE_OUTPUT_DIR)
        output_root.mkdir(parents=True, exist_ok=True)
        print(f"Google Drive mounted. Output root: {output_root}")
        return output_root

    output_root = Path(DEFAULT_LOCAL_OUTPUT_DIR if in_colab() else REPO_ROOT / "colab_runs")
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Using local output root: {output_root}")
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
        command = base_command + ["--config", str(runtime_config_path)]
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


def prepare_environment(skip_install: bool, mount_drive: bool) -> Path:
    ensure_repo_root()
    if not skip_install:
        install_requirements()
    else:
        section("Setup")
        print("Skipping dependency installation.")
        print(f"Working directory: {REPO_ROOT}")

    print_device_info()
    output_root = maybe_mount_drive(mount_drive)

    section("Load Project")
    print(f"Repo root: {REPO_ROOT}")
    print("Relative imports are resolved by running all commands from the repo root.")
    return output_root


def run_one_seed(output_root: Path) -> None:
    section("Train")
    base_config = load_yaml_config(REPO_ROOT / "config.yaml")
    initial_batch_size = int(base_config.get("batch_size", 16))

    def config_builder(batch_size: int) -> Path:
        return build_runtime_config(
            output_root=output_root,
            run_name="one_seed_test",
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
            str(output_root / "ablation_runs"),
            "--seeds",
            *[str(seed) for seed in ablation_seeds],
        ],
        config_path_builder=config_builder,
        initial_batch_size=initial_batch_size,
    )


def run_evaluation(output_root: Path, checkpoint_path: str, batch_size: int | None) -> None:
    section("Evaluate")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_absolute():
        checkpoint = (REPO_ROOT / checkpoint).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    base_config = load_yaml_config(REPO_ROOT / "config.yaml")
    runtime_config_path = build_runtime_config(
        output_root=output_root,
        run_name="evaluation_runtime",
        batch_size=batch_size or int(base_config.get("batch_size", 16)),
    )
    output_path = output_root / "evaluations" / f"{checkpoint.parent.name}_{checkpoint.stem}_test_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        "evaluate.py",
        "--config",
        str(runtime_config_path),
        "--checkpoint",
        str(checkpoint),
        "--split",
        "test",
        "--output-path",
        str(output_path),
    ]
    print(f"Running: {' '.join(shlex.quote(part) for part in command)}")
    return_code, _output = run_streaming(command, cwd=REPO_ROOT)
    if return_code != 0:
        raise RuntimeError(f"Evaluation failed with return code {return_code}")

    section("Save Results")
    print(f"Saved evaluation metrics to: {output_path}")


def print_usage_examples() -> None:
    section("Commands")
    print("One seed test run:")
    print("  python colab_setup.py one-seed --skip-install")
    print("Three seed run:")
    print("  python colab_setup.py three-seed --skip-install")
    print("Ablation run:")
    print("  python colab_setup.py ablation --skip-install")
    print("Evaluate a checkpoint:")
    print(
        "  python colab_setup.py evaluate "
        "--checkpoint /content/drive/MyDrive/goemotions_runs/three_seed_run/seed_13/best.pt "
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
