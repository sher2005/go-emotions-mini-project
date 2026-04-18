from .bert_baseline import BertBaselineClassifier
from .label_aware_bert import LabelAwareBertClassifier


def build_model(config: dict, label_names: list[str], tokenizer):
    model_variant = config.get("model_variant", "label_aware")
    if model_variant == "baseline":
        return BertBaselineClassifier(
            model_name=config["model_name"],
            num_labels=len(label_names),
        )
    if model_variant == "label_aware":
        return LabelAwareBertClassifier(
            model_name=config["model_name"],
            label_names=label_names,
            tokenizer=tokenizer,
        )
    raise ValueError(f"Unsupported model_variant: {model_variant}")


__all__ = ["BertBaselineClassifier", "LabelAwareBertClassifier", "build_model"]
