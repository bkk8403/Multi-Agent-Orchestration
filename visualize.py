"""
Visualization utilities for results.

Publication-ready plotting functions for multi-agent orchestration experiments:
- training curves
- comparison charts
- confusion matrices
- per-domain performance

MODIFICATIONS:
- Removed seaborn dependency (matplotlib-only)
- Avoided global style side effects
- Robust domain union across models
- Safer saving and repeated calls (Streamlit-friendly)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# Matplotlib-only color palette (cycles if more models)
COLORS_10 = [
    "#2563eb", "#7c3aed", "#16a34a", "#059669", "#eab308",
    "#dc2626", "#ea580c", "#8b5cf6", "#0ea5e9", "#a3e635"
]


# -----------------------------
# Helpers
# -----------------------------
def _ensure_dir(save_path: str) -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)


def _pretty_model_name(name: str) -> str:
    """
    Normalize internal keys like:
      'random_forest' -> 'RandomForest'
      'round_robin'   -> 'RoundRobin'
    """
    if not name:
        return name
    parts = str(name).replace("-", "_").split("_")
    return "".join(p[:1].upper() + p[1:] for p in parts if p)


def _safe_close(fig: plt.Figure, show: bool) -> None:
    if show:
        plt.show()
    else:
        plt.close(fig)


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}", fontsize: int = 9) -> None:
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize
        )


# -----------------------------
# Plots
# -----------------------------
def plot_training_curves(
    history: Dict,
    save_path: Optional[str] = None,
    show: bool = False,
    title: str = "Training Curve",
    ylabel: str = "Loss",
) -> None:
    """
    Plot training curve from history dict. Expects key 'loss'.

    history:
      {
        'loss': [...],
        'epoch': [...] (optional)
      }
    """
    if "loss" not in history:
        raise KeyError("History dictionary missing 'loss' key")

    loss_values = history["loss"]
    if not loss_values:
        raise ValueError("Loss values cannot be empty")

    epochs = history.get("epoch", list(range(1, len(loss_values) + 1)))
    if len(epochs) != len(loss_values):
        # fallback safely
        epochs = list(range(1, len(loss_values) + 1))

    logger.info(f"Plotting training curve ({len(loss_values)} points)...")

    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
    ax.plot(epochs, loss_values, linewidth=2, label="Training Loss")

    # Optional trend line
    if len(loss_values) >= 20:
        try:
            z = np.polyfit(np.array(epochs, dtype=float), np.array(loss_values, dtype=float), 3)
            p = np.poly1d(z)
            ax.plot(epochs, p(epochs), "--", alpha=0.6, label="Trend")
        except Exception:
            pass

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    final_loss = float(loss_values[-1])
    ax.annotate(
        f"Final: {final_loss:.4f}",
        xy=(epochs[-1], final_loss),
        xytext=(10, 10),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", alpha=0.8),
        fontsize=9,
    )

    plt.tight_layout()

    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved training curve to {save_path}")

    _safe_close(fig, show)


def plot_comparison_bar(
    results_df: pd.DataFrame,
    save_path: Optional[str] = None,
    show: bool = False,
    sort_by: str = "Accuracy",
) -> None:
    """
    Side-by-side bar plots for accuracy and avg_quality.

    Required columns: Model, Accuracy, Avg_Quality
    """
    required_cols = ["Model", "Accuracy", "Avg_Quality"]
    for c in required_cols:
        if c not in results_df.columns:
            raise KeyError(f"DataFrame missing required column: {c}")

    df = results_df.copy()
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)

    model_names = [str(m) for m in df["Model"].tolist()]
    colors = [COLORS_10[i % len(COLORS_10)] for i in range(len(df))]

    logger.info(f"Plotting comparison bars for {len(df)} models...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=120)

    # Accuracy
    bars1 = axes[0].bar(model_names, df["Accuracy"].values, color=colors, edgecolor="black", alpha=0.85)
    axes[0].set_ylabel("Accuracy", fontsize=12)
    axes[0].set_title("Agent Selection Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.3, axis="y")
    axes[0].tick_params(axis="x", rotation=45)
    _annotate_bars(axes[0], bars1, fmt="{:.3f}", fontsize=9)

    # Avg Quality
    bars2 = axes[1].bar(model_names, df["Avg_Quality"].values, color=colors, edgecolor="black", alpha=0.85)
    axes[1].set_ylabel("Average Quality Score", fontsize=12)
    axes[1].set_title("Task Quality Scores", fontsize=14, fontweight="bold")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3, axis="y")
    axes[1].tick_params(axis="x", rotation=45)
    _annotate_bars(axes[1], bars2, fmt="{:.3f}", fontsize=9)

    plt.tight_layout()

    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved comparison bar to {save_path}")

    _safe_close(fig, show)


def plot_confusion_matrix(
    cm: np.ndarray,
    agent_names: List[str],
    title: str,
    ax: plt.Axes,
    cmap: str = "Blues",
) -> None:
    """
    Plot a single confusion matrix (matplotlib-only).
    """
    cm = np.asarray(cm)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D array. Got shape={cm.shape}")

    n = cm.shape[0]
    if len(agent_names) != n:
        raise ValueError(f"agent_names length {len(agent_names)} != matrix size {n}")

    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(agent_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(agent_names, fontsize=9)
    ax.set_xlabel("Predicted Agent", fontsize=12)
    ax.set_ylabel("True Agent", fontsize=12)

    # Annotate each cell
    max_val = cm.max() if cm.size else 1
    thresh = max_val * 0.5
    for i in range(n):
        for j in range(n):
            val = int(cm[i, j])
            ax.text(
                j, i, str(val),
                ha="center", va="center",
                fontsize=9,
                color="white" if val > thresh else "black"
            )

    # Add colorbar
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_confusion_matrices(
    neural_cm: np.ndarray,
    rf_cm: np.ndarray,
    agent_names: List[str],
    save_path: Optional[str] = None,
    show: bool = False
) -> None:
    """
    Plot confusion matrices for Neural and Random Forest models.
    """
    neural_cm = np.asarray(neural_cm)
    rf_cm = np.asarray(rf_cm)

    if neural_cm.shape != rf_cm.shape:
        raise ValueError(f"Confusion matrix shape mismatch: {neural_cm.shape} vs {rf_cm.shape}")

    logger.info(f"Plotting confusion matrices for {len(agent_names)} agents...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=120)

    plot_confusion_matrix(neural_cm, agent_names, "Neural Orchestrator", axes[0], cmap="Blues")
    plot_confusion_matrix(rf_cm, agent_names, "Random Forest", axes[1], cmap="Greens")

    plt.tight_layout()

    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved confusion matrices to {save_path}")

    _safe_close(fig, show)


def plot_per_domain_performance(
    per_domain_results: Dict[str, Dict[str, float]],
    domains: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    show: bool = False
) -> None:
    """
    Plot accuracy per domain for multiple models.

    per_domain_results:
      {
        "neural": {"emergency": 0.9, "document": 0.8, ...},
        "random_forest": {...}
      }

    Fix:
    - Domains are union across all models (not taken from first model only).
    """
    if not per_domain_results:
        raise ValueError("per_domain_results cannot be empty")

    # Union of domains across models (robust)
    if domains is None:
        dom_set = set()
        for _, d in per_domain_results.items():
            dom_set.update(d.keys())
        domains = sorted(dom_set)

    models = list(per_domain_results.keys())
    pretty_models = [_pretty_model_name(m) for m in models]

    logger.info(f"Plotting per-domain performance for {len(models)} models over {len(domains)} domains...")

    fig, ax = plt.subplots(figsize=(14, 6), dpi=120)

    x = np.arange(len(domains))
    num_models = max(1, len(models))
    width = 0.85 / num_models

    for i, (m_key, m_name) in enumerate(zip(models, pretty_models)):
        color = COLORS_10[i % len(COLORS_10)]
        accs = [float(per_domain_results[m_key].get(d, 0.0)) for d in domains]
        offset = (i - (num_models - 1) / 2.0) * width
        bars = ax.bar(x + offset, accs, width, label=m_name, color=color, edgecolor="black", alpha=0.85)
        _annotate_bars(ax, bars, fmt="{:.2f}", fontsize=8)

    ax.set_xlabel("Domain", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Per-Domain Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(fontsize=10, loc="best")

    plt.tight_layout()

    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved per-domain performance to {save_path}")

    _safe_close(fig, show)


def plot_all_results(
    results_df: pd.DataFrame,
    detailed_results: Dict,
    agent_names: List[str],
    output_dir: str = "results/plots"
) -> None:
    """
    Generate all plots at once.
    """
    logger.info(f"Generating all plots in {output_dir}...")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Training curves (neural + attention if present)
    if "neural" in detailed_results and "history" in detailed_results["neural"]:
        plot_training_curves(
            detailed_results["neural"]["history"],
            save_path=str(out / "training_curves_neural.png"),
            show=False,
            title="Neural Orchestrator Training Curve",
            ylabel="Loss",
        )

    if "attention" in detailed_results and "history" in detailed_results["attention"]:
        plot_training_curves(
            detailed_results["attention"]["history"],
            save_path=str(out / "training_curves_attention.png"),
            show=False,
            title="Attention Orchestrator Training Curve",
            ylabel="Loss",
        )

    # 2) Comparison bar
    plot_comparison_bar(results_df, save_path=str(out / "comparison_bar.png"), show=False)

    # 3) Confusion matrices (if present)
    if "neural" in detailed_results and "random_forest" in detailed_results:
        plot_confusion_matrices(
            detailed_results["neural"]["confusion_matrix"],
            detailed_results["random_forest"]["confusion_matrix"],
            agent_names,
            save_path=str(out / "confusion_matrices.png"),
            show=False
        )

    # 4) Per-domain performance
    per_domain_data: Dict[str, Dict[str, float]] = {}
    for model_name, res in detailed_results.items():
        if isinstance(res, dict) and "per_domain_accuracy" in res:
            per_domain_data[model_name] = res["per_domain_accuracy"]

    if per_domain_data:
        plot_per_domain_performance(
            per_domain_data,
            domains=None,
            save_path=str(out / "per_domain_performance.png"),
            show=False
        )

    logger.info(f"All plots saved to {output_dir}")


if __name__ == "__main__":
    """Test visualization functions."""
    import os

    print("=" * 60)
    print("VISUALIZATION MODULE TEST")
    print("=" * 60)

    os.makedirs("results/plots", exist_ok=True)

    print("\n1. Testing training curves...")
    history = {"loss": [1.4, 1.2, 0.9, 0.7, 0.5, 0.4, 0.35, 0.32, 0.30, 0.28]}
    plot_training_curves(history, "results/plots/test_training.png")
    print("   Training curves saved")

    print("\n2. Testing comparison bar chart with 8 models...")
    results_df = pd.DataFrame({
        "Model": ["Neural", "Attention", "RandomForest", "XGBoost", "Ensemble",
                  "Random", "RoundRobin", "StaticBest"],
        "Accuracy": [0.82, 0.85, 0.75, 0.78, 0.88, 0.17, 0.20, 0.35],
        "Avg_Quality": [0.73, 0.76, 0.70, 0.72, 0.78, 0.55, 0.58, 0.68]
    })
    plot_comparison_bar(results_df, "results/plots/test_comparison.png")
    print("   Comparison bar saved")

    print("\n3. Testing confusion matrices with 6 agents...")
    neural_cm = np.random.randint(0, 50, size=(6, 6))
    rf_cm = np.random.randint(0, 50, size=(6, 6))
    agent_names = ["EmergencyBot", "DocumentBot", "AnalyticsBot",
                   "CreativeBot", "QuickBot", "GeneralistBot"]
    plot_confusion_matrices(neural_cm, rf_cm, agent_names, "results/plots/test_confusion.png")
    print("   Confusion matrices saved")

    print("\n4. Testing per-domain performance with 5 domains...")
    per_domain_data = {
        "neural": {"emergency": 0.92, "document": 0.85, "analytics": 0.80, "creative": 0.78, "general": 0.75},
        "attention": {"emergency": 0.94, "document": 0.87, "analytics": 0.82, "creative": 0.81, "general": 0.77},
        "random_forest": {"emergency": 0.85, "document": 0.78, "analytics": 0.72, "creative": 0.70, "general": 0.68},
        "xgboost": {"emergency": 0.87, "document": 0.81, "analytics": 0.75, "creative": 0.73, "general": 0.71},
        "ensemble": {"emergency": 0.95, "document": 0.90, "analytics": 0.85, "creative": 0.83, "general": 0.80},
    }
    plot_per_domain_performance(per_domain_data, save_path="results/plots/test_per_domain.png")
    print("   Per-domain performance saved")

    print("\n" + "=" * 60)
    print("VISUALIZATION MODULE TEST COMPLETE")
    print("=" * 60)
    print("\nAll test plots saved to: results/plots/")
