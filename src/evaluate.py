"""
Evaluation module — metrics, confusion matrix, attention visualization.
"""

import torch
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def evaluate_model(
    model,
    test_loader,
    device,
    label_names: list[str],
    save_dir: str = "models",
    model_name: str = "custom-transformer",
) -> dict:
    """
    Full evaluation on test set.

    Returns accuracy, F1 (macro/weighted), per-class metrics,
    confusion matrix, and optionally logs to MLflow.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for input_ids, labels in test_loader:
            input_ids = input_ids.to(device)
            logits = model(input_ids)
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())

    # Metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")
    precision_macro = precision_score(all_labels, all_preds, average="macro")
    recall_macro = recall_score(all_labels, all_preds, average="macro")

    report = classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=4,
        output_dict=True,
    )
    report_str = classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=4,
    )

    print(f"\n{'='*60}")
    print(f"TEST RESULTS: {model_name}")
    print(f"{'='*60}")
    print(f"Accuracy:       {accuracy:.4f}")
    print(f"F1 (macro):     {f1_macro:.4f}")
    print(f"F1 (weighted):  {f1_weighted:.4f}")
    print(f"Precision:      {precision_macro:.4f}")
    print(f"Recall:         {recall_macro:.4f}")
    print(f"\n{report_str}")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    if HAS_PLOT:
        plot_confusion_matrix(cm, label_names, save_dir, model_name)
        plot_per_class_f1(report, label_names, save_dir, model_name)

    results = {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "confusion_matrix": cm,
        "report": report,
        "report_str": report_str,
    }

    return results


def plot_confusion_matrix(cm, label_names, save_dir, model_name):
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()

    path = f"{save_dir}/{model_name}_confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {path}")

    if HAS_MLFLOW and mlflow.active_run():
        mlflow.log_artifact(path)


def plot_per_class_f1(report_dict, label_names, save_dir, model_name):
    """Bar chart of per-class F1 scores."""
    f1_scores = [report_dict[name]["f1-score"] for name in label_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(label_names)))
    bars = ax.barh(label_names, f1_scores, color=colors)

    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=9)

    ax.set_xlabel("F1 Score")
    ax.set_title(f"Per-Class F1 — {model_name}")
    ax.set_xlim(0, 1.1)
    plt.tight_layout()

    path = f"{save_dir}/{model_name}_per_class_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Per-class F1 chart saved to {path}")


def compare_models(results: dict, save_dir: str = "models"):
    """
    Compare all models side by side.

    results: dict of {model_name: metrics_dict}
    """
    print(f"\n{'='*70}")
    print("MODEL COMPARISON")
    print(f"{'='*70}")
    print(f"{'Model':<30} {'Accuracy':>10} {'F1 Macro':>10} {'F1 Weighted':>12} {'Params':>12}")
    print("-" * 70)

    for name, metrics in results.items():
        params = metrics.get("parameters", "N/A")
        if isinstance(params, int):
            params = f"{params:,}"
        print(
            f"{name:<30} {metrics['accuracy']:>10.4f} {metrics['f1_macro']:>10.4f} "
            f"{metrics['f1_weighted']:>12.4f} {params:>12}"
        )

    if HAS_PLOT:
        # Grouped bar chart
        model_names = list(results.keys())
        metrics_to_plot = ["accuracy", "f1_macro", "f1_weighted"]
        x = np.arange(len(model_names))
        width = 0.25

        fig, ax = plt.subplots(figsize=(12, 6))
        for i, metric in enumerate(metrics_to_plot):
            values = [results[m][metric] for m in model_names]
            bars = ax.bar(x + i * width, values, width, label=metric.replace("_", " ").title())
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_ylabel("Score")
        ax.set_title("Model Comparison — arXiv Paper Classification")
        ax.set_xticks(x + width)
        ax.set_xticklabels(model_names, rotation=15, ha="right")
        ax.legend()
        ax.set_ylim(0, 1.15)
        plt.tight_layout()

        path = f"{save_dir}/model_comparison.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"\nComparison chart saved to {path}")
