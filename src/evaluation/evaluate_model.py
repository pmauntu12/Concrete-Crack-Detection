from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from reportlab.lib import colors as rl_colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import GRAPHS_DIR, REPORTS_DIR


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, object]:
    """Compute classification metrics focused on Crack detection."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    if len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, y_prob))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
    else:
        auc = 0.0
        fpr, tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])

    return {
        "model_name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
    }


def save_confusion_matrix_plot(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Crack (0)", "Crack (1)"],
        yticklabels=["No Crack (0)", "Crack (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def save_combined_roc_plot(results: List[Dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=150)
    for res in results:
        ax.plot(
            res["fpr"],
            res["tpr"],
            linewidth=2,
            label=f"{res['model_name']} (AUC = {res['roc_auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Crack Recall)")
    ax.set_title("ROC Curve Comparison Across Experiments")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def save_metric_comparison_chart(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    melted = df.melt(id_vars=["model_name"], value_vars=metrics, var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    sns.barplot(data=melted, x="Metric", y="Score", hue="model_name", ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Model 1 vs Model 2 vs Model 3 Performance Comparison")
    ax.legend(title="Experiment", loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def generate_pdf_report(
    summary_df: pd.DataFrame,
    roc_path: Path,
    bar_path: Path,
    out_pdf_path: Path = REPORTS_DIR / "evaluation_report.pdf",
) -> None:
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_pdf_path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Concrete Crack Detection — Evaluation Report", styles["Title"]))
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Comparison of three RBF-SVM experiments on the test split: "
            "(1) Handcrafted DIP features only, (2) Pretrained ResNet18 deep features only, "
            "and (3) Hybrid DIP + ResNet18 feature fusion.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 12))

    table_data = [["Model", "Accuracy", "Precision", "Crack Recall", "F1-Score", "ROC-AUC"]]
    for _, row in summary_df.iterrows():
        table_data.append([
            str(row["model_name"]),
            f"{row['accuracy']:.4f}",
            f"{row['precision']:.4f}",
            f"{row['recall']:.4f}",
            f"{row['f1_score']:.4f}",
            f"{row['roc_auc']:.4f}",
        ])

    table = Table(table_data, hAlign="LEFT")
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#1E293B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, rl_colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#F8FAFC")]),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("PADDING", (0, 0), (-1, -1), 6),
        ])
    )
    story.append(table)
    story.append(Spacer(1, 14))

    for img_path, caption in [
        (bar_path, "Metric Comparison Bar Chart"),
        (roc_path, "ROC Curve Comparison"),
    ]:
        if img_path.exists():
            story.append(Paragraph(caption, styles["Heading3"]))
            story.append(RLImage(str(img_path), width=430, height=270))
            story.append(Spacer(1, 10))

    story.append(Paragraph("Methodological Note (SDNET2018)", styles["Heading3"]))
    story.append(
        Paragraph(
            "SDNET2018 sub-images are cropped from larger concrete surfaces. "
            "Where parent concrete surface identifiers are unavailable, stratified sub-image splitting "
            "may place neighboring crops across train and test sets; this limitation should be noted "
            "in academic reporting.",
            styles["BodyText"],
        )
    )

    doc.build(story)


def save_all_evaluation_artifacts(results: List[Dict[str, object]]) -> pd.DataFrame:
    rows = []
    for res in results:
        safe_name = (
            str(res["model_name"])
            .lower()
            .replace(" ", "_")
            .replace("+", "plus")
            .replace("(", "")
            .replace(")", "")
        )
        cm_path = GRAPHS_DIR / f"cm_{safe_name}.png"
        save_confusion_matrix_plot(res["confusion_matrix"], str(res["model_name"]), cm_path)
        rows.append({
            "model_name": res["model_name"],
            "accuracy": res["accuracy"],
            "precision": res["precision"],
            "recall": res["recall"],
            "f1_score": res["f1_score"],
            "roc_auc": res["roc_auc"],
        })

    summary_df = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    roc_path = GRAPHS_DIR / "roc_comparison.png"
    bar_path = GRAPHS_DIR / "metrics_comparison.png"
    save_combined_roc_plot(results, roc_path)
    save_metric_comparison_chart(summary_df, bar_path)
    generate_pdf_report(summary_df, roc_path, bar_path)
    return summary_df
