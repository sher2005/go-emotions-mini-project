from __future__ import annotations

import argparse

import numpy as np
from torch import nn
from torch.optim import AdamW

from data import create_dataloaders, load_goemotions
from models import build_model
from utils import (
    ClassBalancedBCELoss,
    append_jsonl,
    build_scheduler,
    ensure_dir,
    evaluate_model,
    get_device,
    load_checkpoint,
    load_config,
    save_checkpoint,
    save_json,
    set_seed,
    setup_logging,
    summarize_metrics,
    train_one_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train label-aware BERT on GoEmotions.")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for the checkpoint directory.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of seeds to override the config.",
    )
    parser.add_argument(
        "--model-variant",
        type=str,
        choices=["baseline", "label_aware"],
        default=None,
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--disable-cb-loss",
        action="store_true",
        help="Use plain BCEWithLogitsLoss instead of class-balanced BCE.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional experiment name saved with the run config.",
    )
    return parser.parse_args()


def aggregate_seed_metrics(seed_results: list[dict[str, float]]) -> dict[str, float]:
    keys = [key for key in seed_results[0].keys() if key != "seed"]
    aggregated = {}
    for key in keys:
        values = [result[key] for result in seed_results]
        aggregated[f"{key}_mean"] = float(np.mean(values))
        aggregated[f"{key}_std"] = float(np.std(values))
    return aggregated


def run_training(config: dict) -> dict[str, object]:
    output_dir = ensure_dir(config["output_dir"])
    save_json(config, output_dir / "resolved_config.json")

    dataset_bundle = load_goemotions(config)
    label_names = dataset_bundle["label_names"]
    device = get_device()

    seed_summaries = []
    for seed in config["seeds"]:
        seed_dir = ensure_dir(output_dir / f"seed_{seed}")
        logger = setup_logging(f"goemotions.seed.{seed}", seed_dir / "train.log")
        history_path = seed_dir / "history.jsonl"

        set_seed(seed)
        dataloaders = create_dataloaders(
            dataset_bundle=dataset_bundle,
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            train_seed=seed,
        )

        model = build_model(
            config=config,
            label_names=label_names,
            tokenizer=dataset_bundle["tokenizer"],
        ).to(device)

        if config.get("use_class_balanced_loss", True):
            loss_fn = ClassBalancedBCELoss(
                class_counts=dataset_bundle["class_counts"],
                beta=config["beta"],
            ).to(device)
        else:
            loss_fn = nn.BCEWithLogitsLoss().to(device)

        optimizer = AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

        total_steps = len(dataloaders["train"]) * config["epochs"]
        scheduler = build_scheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            scheduler_name=config.get("scheduler_name", "slanted_triangular"),
            warmup_ratio=config.get("warmup_ratio", 0.1),
            cut_frac=config.get("slanted_triangular_cut_frac", 0.1),
            ratio=config.get("slanted_triangular_ratio", 32),
        )

        logger.info(
            "training seed=%d device=%s total_steps=%d experiment=%s model_variant=%s cb_loss=%s",
            seed,
            device,
            total_steps,
            config.get("experiment_name", "unnamed"),
            config.get("model_variant", "label_aware"),
            config.get("use_class_balanced_loss", True),
        )
        best_macro_f1 = -1.0

        for epoch in range(1, config["epochs"] + 1):
            train_loss = train_one_epoch(
                model=model,
                dataloader=dataloaders["train"],
                optimizer=optimizer,
                scheduler=scheduler,
                loss_fn=loss_fn,
                device=device,
                log_every=config["log_every"],
                logger=logger,
            )

            validation_metrics = evaluate_model(
                model=model,
                dataloader=dataloaders["validation"],
                device=device,
                label_names=label_names,
                threshold=config["threshold"],
                top_ks=config["top_ks"],
                loss_fn=loss_fn,
                tune_thresholds=config.get("tune_thresholds_on_validation", True),
                label_report_k=config.get("label_report_k", 10),
                threshold_source="validation_macro_f1_tuned",
            )

            summary = summarize_metrics(validation_metrics)
            summary["train_loss"] = float(train_loss)
            summary["epoch"] = epoch
            summary["seed"] = seed
            append_jsonl(history_path, summary)

            logger.info(
                "epoch=%d train_loss=%.4f val_loss=%.4f macro_f1=%.4f micro_f1=%.4f paper_topk=%.4f top1_single=%.4f top3_multi=%.4f",
                epoch,
                train_loss,
                summary.get("loss", 0.0),
                summary["macro_f1"],
                summary["micro_f1"],
                summary.get("paper_top_k_accuracy", 0.0),
                summary.get("top_1_accuracy_single_label", 0.0),
                summary.get("top_3_accuracy_multi_label", 0.0),
            )

            save_checkpoint(
                checkpoint_path=seed_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                config=config,
                label_names=label_names,
                metrics=validation_metrics,
                thresholds=validation_metrics.get("thresholds_list"),
            )

            if validation_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = validation_metrics["macro_f1"]
                save_checkpoint(
                    checkpoint_path=seed_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    config=config,
                    label_names=label_names,
                    metrics=validation_metrics,
                    thresholds=validation_metrics.get("thresholds_list"),
                )
                save_json(validation_metrics, seed_dir / "best_validation_metrics.json")
                save_json(
                    {
                        "threshold_source": validation_metrics.get("threshold_source"),
                        "thresholds": validation_metrics.get("thresholds", {}),
                    },
                    seed_dir / "tuned_thresholds.json",
                )

        best_checkpoint = load_checkpoint(seed_dir / "best.pt", model=model, map_location=device)
        selected_thresholds = best_checkpoint.get("thresholds", config["threshold"])
        test_metrics = evaluate_model(
            model=model,
            dataloader=dataloaders["test"],
            device=device,
            label_names=label_names,
            threshold=selected_thresholds,
            top_ks=config["top_ks"],
            loss_fn=loss_fn,
            tune_thresholds=False,
            label_report_k=config.get("label_report_k", 10),
            threshold_source="best_validation_thresholds",
        )
        save_json(test_metrics, seed_dir / "test_metrics.json")

        test_summary = summarize_metrics(test_metrics)
        seed_summaries.append({"seed": seed, **test_summary})
        logger.info(
            "test macro_f1=%.4f micro_f1=%.4f paper_topk=%.4f top1_single=%.4f top3_multi=%.4f",
            test_summary["macro_f1"],
            test_summary["micro_f1"],
            test_summary.get("paper_top_k_accuracy", 0.0),
            test_summary.get("top_1_accuracy_single_label", 0.0),
            test_summary.get("top_3_accuracy_multi_label", 0.0),
        )

    save_json({"per_seed": seed_summaries}, output_dir / "all_test_metrics.json")
    aggregated = aggregate_seed_metrics(seed_summaries)
    save_json(aggregated, output_dir / "aggregate_test_metrics.json")

    return {
        "per_seed": seed_summaries,
        "aggregate": aggregated,
        "output_dir": str(output_dir),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    config.setdefault("experiment_name", "proposed")
    config.setdefault("model_variant", "label_aware")
    config.setdefault("use_class_balanced_loss", True)

    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if args.model_variant is not None:
        config["model_variant"] = args.model_variant
    if args.disable_cb_loss:
        config["use_class_balanced_loss"] = False
    if args.experiment_name is not None:
        config["experiment_name"] = args.experiment_name

    results = run_training(config)

    print("Finished training.")
    for key, value in results["aggregate"].items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
