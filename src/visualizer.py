"""
visualizer.py
-------------
Visualization utilities for the Product Inconsistency Detector.
Generates annotated product cards, score distributions, and confusion matrices.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from PIL import Image
import requests
from io import BytesIO
from typing import List, Optional
import warnings
warnings.filterwarnings("ignore")

# ── Style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#444466",
    "axes.labelcolor":  "#e0e0ff",
    "xtick.color":      "#aaaacc",
    "ytick.color":      "#aaaacc",
    "text.color":       "#e0e0ff",
    "grid.color":       "#2a2a4a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
})

COLOR_OK      = "#2ecc71"
COLOR_FLAG    = "#e74c3c"
COLOR_NEUTRAL = "#9b59b6"


# ─────────────────────────────────────────────────────────────
#  Score Distribution Plot
# ─────────────────────────────────────────────────────────────

def plot_score_distribution(results_df: pd.DataFrame,
                             threshold: float = 0.25,
                             save_path: Optional[str] = None):
    """Plot a histogram of similarity scores with threshold line."""
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0f0f1a")

    scores = results_df["similarity_score"].values
    colors = [COLOR_FLAG if s < threshold else COLOR_OK for s in scores]

    ax.hist(scores, bins=20, color=COLOR_NEUTRAL, edgecolor="#0f0f1a", alpha=0.7, label="All scores")

    # Overlay consistent vs mismatch
    if "predicted_label" in results_df.columns:
        ok_scores  = results_df[results_df["predicted_label"] == "consistent"]["similarity_score"]
        bad_scores = results_df[results_df["predicted_label"] == "mismatch"]["similarity_score"]
        ax.hist(ok_scores,  bins=15, color=COLOR_OK,   alpha=0.6, label="✅ Consistent")
        ax.hist(bad_scores, bins=15, color=COLOR_FLAG,  alpha=0.6, label="⚠️ Mismatch")

    ax.axvline(threshold, color="#f39c12", linewidth=2.5, linestyle="--",
               label=f"Threshold = {threshold:.2f}")

    ax.set_title("Similarity Score Distribution", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Cosine Similarity Score", fontsize=12)
    ax.set_ylabel("Number of Products", fontsize=12)
    ax.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff")
    ax.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualizer] Saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
#  Product Card Grid
# ─────────────────────────────────────────────────────────────

def _fetch_image(url: str, size=(200, 200)) -> Optional[np.ndarray]:
    """Fetch and resize an image from URL."""
    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB").resize(size)
        return np.array(img)
    except Exception:
        blank = np.full((*size[::-1], 3), 30, dtype=np.uint8)
        return blank


def plot_product_cards(results_df: pd.DataFrame,
                       n_cols: int = 4,
                       max_products: int = 12,
                       save_path: Optional[str] = None):
    """
    Display a grid of product cards annotated with their similarity scores and flags.
    """
    df = results_df.head(max_products).reset_index(drop=True)
    n = len(df)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4.5))
    fig.patch.set_facecolor("#0f0f1a")
    axes = np.array(axes).flatten()

    for i, row in df.iterrows():
        ax = axes[i]
        # Load image
        if "image_url" in row and row["image_url"]:
            img_arr = _fetch_image(row["image_url"])
        else:
            img_arr = np.full((200, 200, 3), 30, dtype=np.uint8)

        ax.imshow(img_arr)
        ax.axis("off")

        # Color border by prediction
        is_ok = row.get("predicted_label", "mismatch") == "consistent"
        border_color = COLOR_OK if is_ok else COLOR_FLAG
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(4)
            spine.set_visible(True)

        score = row.get("similarity_score", 0.0)
        flag  = "✅ OK" if is_ok else "⚠️ FLAGGED"
        title = str(row.get("title", ""))[:40] + ("..." if len(str(row.get("title", ""))) > 40 else "")

        ax.set_title(f"{flag}\n{title}\nScore: {score:.3f}",
                     fontsize=8, color=border_color, pad=6,
                     fontweight="bold", wrap=True)

    # Hide unused axes
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Product Catalog — Inconsistency Detection Results",
                 fontsize=15, fontweight="bold", color="#e0e0ff", y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualizer] Saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
#  Confusion Matrix
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(results_df: pd.DataFrame,
                           save_path: Optional[str] = None):
    """Plot a styled confusion matrix (requires true_label column)."""
    if "true_label" not in results_df.columns:
        print("[Visualizer] No true_label column — skipping confusion matrix.")
        return

    from sklearn.metrics import confusion_matrix
    labels = ["consistent", "mismatch"]
    cm = confusion_matrix(results_df["true_label"], results_df["predicted_label"], labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0f0f1a")

    sns.heatmap(cm, annot=True, fmt="d", cmap="magma",
                xticklabels=labels, yticklabels=labels,
                linewidths=2, linecolor="#0f0f1a",
                ax=ax, cbar_kws={"shrink": 0.8})

    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualizer] Saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
#  Summary Dashboard
# ─────────────────────────────────────────────────────────────

def plot_summary_dashboard(results_df: pd.DataFrame,
                            threshold: float = 0.25,
                            save_path: Optional[str] = None):
    """
    Render a 2x2 summary dashboard:
    - Score distribution
    - Pie chart of consistent vs mismatch
    - Top-10 lowest scored (most suspicious)
    - Score by category (if available)
    """
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle("🔍 Product Inconsistency Detector — Summary Dashboard",
                 fontsize=18, fontweight="bold", color="#e0e0ff", y=0.98)

    # ── 1. Score Distribution ──────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1)
    scores    = results_df["similarity_score"].values
    ok_mask   = results_df["predicted_label"] == "consistent"
    bad_mask  = ~ok_mask
    ax1.hist(scores[ok_mask],  bins=12, color=COLOR_OK,   alpha=0.75, label="✅ Consistent")
    ax1.hist(scores[bad_mask], bins=12, color=COLOR_FLAG,  alpha=0.75, label="⚠️ Mismatch")
    ax1.axvline(threshold, color="#f39c12", linewidth=2.5, linestyle="--",
                label=f"Threshold={threshold:.2f}")
    ax1.set_title("Score Distribution", fontweight="bold")
    ax1.set_xlabel("Cosine Similarity")
    ax1.set_ylabel("Count")
    ax1.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff", fontsize=9)
    ax1.grid(True)

    # ── 2. Pie Chart ───────────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    n_ok  = ok_mask.sum()
    n_bad = bad_mask.sum()
    wedge_props = {"linewidth": 2, "edgecolor": "#0f0f1a"}
    ax2.pie([n_ok, n_bad],
            labels=[f"Consistent\n({n_ok})", f"Mismatch\n({n_bad})"],
            colors=[COLOR_OK, COLOR_FLAG],
            autopct="%1.1f%%", startangle=140,
            wedgeprops=wedge_props,
            textprops={"color": "#e0e0ff", "fontsize": 11})
    ax2.set_title("Catalog Health", fontweight="bold")

    # ── 3. Top Suspicious Listings ────────────────────────────
    ax3 = fig.add_subplot(2, 2, 3)
    top_bad = results_df.nsmallest(10, "similarity_score")
    bar_colors = [COLOR_FLAG if s < threshold else COLOR_OK
                  for s in top_bad["similarity_score"]]
    bars = ax3.barh(range(len(top_bad)), top_bad["similarity_score"],
                    color=bar_colors, edgecolor="#0f0f1a", height=0.6)
    ax3.set_yticks(range(len(top_bad)))
    ax3.set_yticklabels(
        [f"{row.product_id}: {str(row.title)[:30]}..." for _, row in top_bad.iterrows()],
        fontsize=8
    )
    ax3.axvline(threshold, color="#f39c12", linewidth=1.5, linestyle="--")
    ax3.set_title("Top-10 Most Suspicious Listings", fontweight="bold")
    ax3.set_xlabel("Similarity Score")
    ax3.grid(True, axis="x")

    # ── 4. Score by Category ──────────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4)
    if "category" in results_df.columns:
        cat_means = results_df.groupby("category")["similarity_score"].mean().sort_values()
        colors_cat = [COLOR_FLAG if v < threshold else COLOR_OK for v in cat_means.values]
        ax4.barh(cat_means.index, cat_means.values, color=colors_cat, edgecolor="#0f0f1a")
        ax4.axvline(threshold, color="#f39c12", linewidth=1.5, linestyle="--",
                    label=f"Threshold={threshold:.2f}")
        ax4.set_title("Avg. Similarity by Category", fontweight="bold")
        ax4.set_xlabel("Mean Similarity Score")
        ax4.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff", fontsize=9)
        ax4.grid(True, axis="x")
    else:
        ax4.text(0.5, 0.5, "No category data available", ha="center", va="center",
                 transform=ax4.transAxes, fontsize=13, color="#aaaacc")
        ax4.set_title("Avg. Similarity by Category", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualizer] Dashboard saved → {save_path}")
    plt.show()
