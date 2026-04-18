from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

from train import run_training
from utils import ensure_dir, load_config, save_json


EXPERIMENTS = [
    {
        "name": "bert_base_baseline",
        "model_variant": "baseline",
        "use_class_balanced_loss": False,
    },
    {
        "name": "bert_cb_only",
        "model_variant": "baseline",
        "use_class_balanced_loss": True,
    },
    {
        "name": "bert_laa_only",
        "model_variant": "label_aware",
        "use_class_balanced_loss": False,
    },
    {
        "name": "proposed_laa_cb",
        "model_variant": "label_aware",
        "use_class_balanced_loss": True,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GoEmotions ablation experiments.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="ablation_runs",
        help="Directory where all ablation outputs will be stored.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override for the ablation seed list.",
    )
    return parser.parse_args()


def format_markdown_table(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Model | Macro F1 (mean) | Macro F1 Std (+/-) | Micro F1 (mean) | Paper Top-k (mean) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['macro_f1_mean']:.3f} | {row['macro_f1_std']:.3f} | "
            f"{row['micro_f1_mean']:.3f} | {row['paper_top_k_accuracy_mean']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    base_config = load_config(args.config)
    root_output_dir = ensure_dir(args.output_dir)
    seeds = args.seeds or base_config.get("ablation_seeds") or base_config["seeds"]

    all_results = {}
    table_rows = []

    for experiment in EXPERIMENTS:
        experiment_config = deepcopy(base_config)
        experiment_config["experiment_name"] = experiment["name"]
        experiment_config["model_variant"] = experiment["model_variant"]
        experiment_config["use_class_balanced_loss"] = experiment["use_class_balanced_loss"]
        experiment_config["seeds"] = seeds
        experiment_config["output_dir"] = str(Path(root_output_dir) / experiment["name"])

        result = run_training(experiment_config)
        all_results[experiment["name"]] = result
        table_rows.append(
            {
                "model": experiment["name"],
                "macro_f1_mean": result["aggregate"]["macro_f1_mean"],
                "macro_f1_std": result["aggregate"]["macro_f1_std"],
                "micro_f1_mean": result["aggregate"]["micro_f1_mean"],
                "paper_top_k_accuracy_mean": result["aggregate"]["paper_top_k_accuracy_mean"],
            }
        )

    summary = {
        "seeds": seeds,
        "table_rows": table_rows,
        "markdown_table": format_markdown_table(table_rows),
        "results": all_results,
    }
    save_json(summary, Path(root_output_dir) / "ablation_summary.json")
    markdown_table = summary["markdown_table"]
    (Path(root_output_dir) / "ablation_summary.md").write_text(markdown_table + "\n", encoding="utf-8")
    with (Path(root_output_dir) / "ablation_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    print(markdown_table)


if __name__ == "__main__":
    main()
