# GoEmotions Label-Aware Attention

Production-ready PyTorch + Hugging Face implementation of fine-grained emotion detection on GoEmotions using:

- `bert-base-cased`
- label-aware bilinear attention
- class-balanced BCE loss
- validation-tuned per-label thresholds
- paper-aligned top-k reporting
- multi-seed training and checkpointing

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --config config.yaml
```

Baseline without class-balanced loss:

```bash
python train.py --config config.yaml --model-variant baseline --disable-cb-loss --output-dir checkpoints_baseline
```

Run the 4-way ablation table over 10 seeds:

```bash
python run_ablations.py --config config.yaml --output-dir ablation_runs
```

## Evaluate

```bash
python evaluate.py --config config.yaml --checkpoint checkpoints/seed_13/best.pt --split test
```

## Run on Google Colab

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Prepare the environment and mount Drive:

```bash
python colab_setup.py setup
```

Run a one-seed experiment:

```bash
python colab_setup.py one-seed --skip-install
```

Run the ablation suite:

```bash
python colab_setup.py ablation --skip-install
```

Evaluate a saved checkpoint:

```bash
python colab_setup.py evaluate --checkpoint /content/drive/MyDrive/goemotions_runs/one_seed_run/seed_13/best.pt --skip-install
```

## Notes

- The paper-aligned dataset setup is the Hugging Face `go_emotions` `simplified` configuration. The `raw` config is per-rater annotation data and is not directly comparable.
- Per-label thresholds are tuned on the validation split to optimize macro F1 and then reused for test evaluation.
- Top-k reporting now follows the methodology PDF:
  - single-label examples use Top-1 correctness
  - multi-label examples require all true labels to appear in Top-3
- Auxiliary example-level Top-k hit-rate metrics are still saved for analysis.
- Each seed directory saves:
  - `best.pt` / `last.pt`
  - `best_validation_metrics.json`
  - `test_metrics.json`
  - `tuned_thresholds.json`
  - `history.jsonl`
  - `train.log`
