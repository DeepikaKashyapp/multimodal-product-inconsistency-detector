"""
evaluate.py
-----------
Standalone accuracy evaluation for the Multimodal Product Inconsistency Detector.

Wires together:
  - CLIPEncoder.encode_images(List[PIL.Image | str]) -> np.ndarray (N, 512)
  - CLIPEncoder.encode_texts(List[str])              -> np.ndarray (N, 512)
  - cosine_similarity_pairwise(img_emb, txt_emb)     -> np.ndarray (N,) float32
  - ProductTriageSystem.flag_listings(...)            -> pd.DataFrame

Run:
    python evaluate.py

Outputs (written to outputs/):
  - eval_results.csv          – per-product scores and verdicts
  - confusion_matrix.png
  - roc_curve.png
  - threshold_sweep.png
  - score_distribution.png
  - accuracy_report.txt
"""

import os
import sys
import json
import time
import warnings
import io

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import requests
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from clip_encoder import CLIPEncoder
from similarity import cosine_similarity_pairwise, ProductTriageSystem

# ─────────────────────────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_THRESHOLD = 0.25
# Always resolve outputs/ relative to this script's own directory,
# not the shell's cwd — ensures correct path regardless of sandbox.
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Dark plot style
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
C_OK   = "#2ecc71"
C_FLAG = "#e74c3c"
C_NEU  = "#9b59b6"
C_GOLD = "#f39c12"

# ─────────────────────────────────────────────────────────────────────────────
#  Labeled Test Dataset
#  Ground-truth labels verified by hand for each image-title pair.
# ─────────────────────────────────────────────────────────────────────────────
TEST_CATALOG = [
    # ── CONSISTENT pairs (title accurately describes the image) ──────────
    {
        "product_id": "C01",
        "title": "Red Running Sneakers - Lightweight Athletic Shoes for Men",
        "image_url": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=400",
        "category": "Footwear",
        "label": "consistent",
    },
    {
        "product_id": "C02",
        "title": "Wireless Noise-Cancelling Headphones - Bluetooth Over-Ear",
        "image_url": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=400",
        "category": "Electronics",
        "label": "consistent",
    },
    {
        "product_id": "C03",
        "title": "Non-Slip Yoga Mat - 6mm Thick Exercise Mat for Gym",
        "image_url": "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=400",
        "category": "Sports",
        "label": "consistent",
    },
    {
        "product_id": "C04",
        "title": "RGB Mechanical Gaming Keyboard - Tenkeyless Backlit",
        "image_url": "https://images.unsplash.com/photo-1587829741301-dc798b83add3?w=400",
        "category": "Electronics",
        "label": "consistent",
    },
    {
        "product_id": "C05",
        "title": "Ceramic Indoor Plant Pot - Modern Minimalist Planter",
        "image_url": "https://images.unsplash.com/photo-1485955900006-10f4d324d411?w=400",
        "category": "Home & Garden",
        "label": "consistent",
    },
    {
        "product_id": "C06",
        "title": "Laptop Computer - 15 inch Screen Slim Ultrabook",
        "image_url": "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=400",
        "category": "Electronics",
        "label": "consistent",
    },
    {
        "product_id": "C07",
        "title": "Optical Wired Gaming Mouse - High DPI RGB LED",
        "image_url": "https://images.unsplash.com/photo-1527864550417-7fd91fc51a46?w=400",
        "category": "Electronics",
        "label": "consistent",
    },
    {
        "product_id": "C08",
        "title": "Stainless Steel Insulated Water Bottle - 1 Litre Flask",
        "image_url": "https://images.unsplash.com/photo-1602143407151-7111542de6e8?w=400",
        "category": "Kitchen",
        "label": "consistent",
    },
    {
        "product_id": "C09",
        "title": "Analog Minimalist Wristwatch with Leather Strap",
        "image_url": "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=400",
        "category": "Accessories",
        "label": "consistent",
    },
    {
        "product_id": "C10",
        "title": "Adjustable Dumbbell Set - Rubber Coated Weights for Home Gym",
        "image_url": "https://images.unsplash.com/photo-1517836357463-d25dfeac3438?w=400",
        "category": "Sports",
        "label": "consistent",
    },
    # ── MISMATCH pairs (title describes a completely different product) ───
    {
        "product_id": "M01",
        "title": "Insulated Stainless Steel Coffee Travel Mug - 16oz Thermos",
        "image_url": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=400",
        # Image: sneakers — title: mug → mismatch
        "category": "Kitchen",
        "label": "mismatch",
    },
    {
        "product_id": "M02",
        "title": "Slim RFID-Blocking Leather Bifold Wallet for Men",
        "image_url": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=400",
        # Image: headphones — title: wallet → mismatch
        "category": "Accessories",
        "label": "mismatch",
    },
    {
        "product_id": "M03",
        "title": "Women's Polarized UV400 Cat Eye Sunglasses",
        "image_url": "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=400",
        # Image: yoga mat — title: sunglasses → mismatch
        "category": "Accessories",
        "label": "mismatch",
    },
    {
        "product_id": "M04",
        "title": "Luxury Floral Eau de Parfum Perfume Bottle - 100ml",
        "image_url": "https://images.unsplash.com/photo-1587829741301-dc798b83add3?w=400",
        # Image: keyboard — title: perfume → mismatch
        "category": "Beauty",
        "label": "mismatch",
    },
    {
        "product_id": "M05",
        "title": "Professional Chef Knife - 8 inch Stainless Steel Kitchen Knife",
        "image_url": "https://images.unsplash.com/photo-1485955900006-10f4d324d411?w=400",
        # Image: plant pot — title: knife → mismatch
        "category": "Kitchen",
        "label": "mismatch",
    },
    {
        "product_id": "M06",
        "title": "Bluetooth Portable Speaker - Waterproof Outdoor Bass Boom",
        "image_url": "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=400",
        # Image: laptop — title: speaker → mismatch
        "category": "Electronics",
        "label": "mismatch",
    },
    {
        "product_id": "M07",
        "title": "Men's Running Shorts - Lightweight Breathable Athletic Wear",
        "image_url": "https://images.unsplash.com/photo-1527864550417-7fd91fc51a46?w=400",
        # Image: mouse — title: shorts → mismatch
        "category": "Clothing",
        "label": "mismatch",
    },
    {
        "product_id": "M08",
        "title": "Ceramic Non-Stick Frying Pan - 28cm Induction Cookware",
        "image_url": "https://images.unsplash.com/photo-1602143407151-7111542de6e8?w=400",
        # Image: water bottle — title: frying pan → mismatch
        "category": "Kitchen",
        "label": "mismatch",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
#  Image Fetcher
# ─────────────────────────────────────────────────────────────────────────────

def fetch_image(url: str, timeout: int = 12) -> Image.Image:
    """Download and return a PIL RGB image; returns a dark placeholder on failure."""
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        print(f"  ⚠  Could not fetch {url[:60]}... | {e}")
        return Image.new("RGB", (224, 224), (20, 20, 35))


# ─────────────────────────────────────────────────────────────────────────────
#  Threshold sweep helper
# ─────────────────────────────────────────────────────────────────────────────

def sweep_thresholds(scores: np.ndarray,
                     true_binary: np.ndarray,
                     thresholds: np.ndarray) -> pd.DataFrame:
    """Return accuracy, precision, recall, F1 for every candidate threshold."""
    rows = []
    for t in thresholds:
        preds = (scores < t).astype(int)
        rows.append({
            "threshold": round(float(t), 4),
            "accuracy":  round(accuracy_score(true_binary, preds), 4),
            "precision": round(precision_score(true_binary, preds, zero_division=0), 4),
            "recall":    round(recall_score(true_binary, preds, zero_division=0), 4),
            "f1":        round(f1_score(true_binary, preds, zero_division=0), 4),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
#  Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(results_df: pd.DataFrame, threshold: float, path: str):
    labels = ["consistent", "mismatch"]
    cm = confusion_matrix(results_df["true_label"],
                          results_df["predicted_label"], labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#0f0f1a")
    sns.heatmap(cm, annot=True, fmt="d", cmap="magma",
                xticklabels=labels, yticklabels=labels,
                linewidths=2, linecolor="#0f0f1a", ax=ax,
                annot_kws={"size": 18, "weight": "bold"},
                cbar_kws={"shrink": 0.75})
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(
        f"Confusion Matrix  (threshold = {threshold:.2f})\n"
        f"TP={tp}  FP={fp}  TN={tn}  FN={fn}",
        fontsize=13, fontweight="bold", pad=14
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def plot_roc_curve(true_binary: np.ndarray, scores: np.ndarray, path: str):
    # Higher score = more consistent, so invert for mismatch-as-positive
    fpr, tpr, _ = roc_curve(true_binary, -scores)
    auc = roc_auc_score(true_binary, -scores)
    ap  = average_precision_score(true_binary, -scores)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0f0f1a")

    # ROC
    ax = axes[0]
    ax.plot(fpr, tpr, color="#6c63ff", linewidth=2.5, label=f"CLIP (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#444466", linewidth=1.5,
            linestyle="--", label="Random (AUC = 0.50)")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#6c63ff")
    ax.set_title("ROC Curve", fontweight="bold", fontsize=13)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff")
    ax.grid(True)

    # Precision-Recall
    ax = axes[1]
    prec, rec, _ = precision_recall_curve(true_binary, -scores)
    ax.plot(rec, prec, color=C_GOLD, linewidth=2.5, label=f"CLIP (AP = {ap:.3f})")
    ax.fill_between(rec, prec, alpha=0.12, color=C_GOLD)
    ax.set_title("Precision–Recall Curve", fontweight="bold", fontsize=13)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")
    return auc, ap


def plot_threshold_sweep(sweep_df: pd.DataFrame, best_thresh: float, path: str):
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor("#0f0f1a")
    ax.plot(sweep_df["threshold"], sweep_df["f1"],        color=C_GOLD,  lw=2.5, label="F1")
    ax.plot(sweep_df["threshold"], sweep_df["accuracy"],  color=C_OK,    lw=2,   label="Accuracy",  linestyle="--")
    ax.plot(sweep_df["threshold"], sweep_df["precision"], color="#3b82f6",lw=2,  label="Precision", linestyle=":")
    ax.plot(sweep_df["threshold"], sweep_df["recall"],    color=C_FLAG,   lw=2,  label="Recall",    linestyle="-.")
    ax.axvline(best_thresh, color="#e0e0ff", lw=2, linestyle="--",
               label=f"Best threshold = {best_thresh:.3f}")
    ax.axvline(DEFAULT_THRESHOLD, color="#666680", lw=1.5, linestyle=":",
               label=f"Default = {DEFAULT_THRESHOLD}")
    ax.set_title("Metric vs. Similarity Threshold", fontweight="bold", fontsize=13)
    ax.set_xlabel("Similarity Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff", fontsize=9)
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def plot_score_distribution(results_df: pd.DataFrame, threshold: float, path: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0f0f1a")

    ok_scores  = results_df[results_df["true_label"] == "consistent"]["similarity_score"]
    bad_scores = results_df[results_df["true_label"] == "mismatch"]["similarity_score"]

    # Histogram
    ax = axes[0]
    ax.hist(ok_scores,  bins=8, color=C_OK,   alpha=0.75, label="✅ Consistent", edgecolor="#0f0f1a")
    ax.hist(bad_scores, bins=8, color=C_FLAG,  alpha=0.75, label="⚠️ Mismatch",   edgecolor="#0f0f1a")
    ax.axvline(threshold, color=C_GOLD, lw=2.5, linestyle="--",
               label=f"Threshold = {threshold:.2f}")
    ax.set_title("Score Distribution by True Label", fontweight="bold", fontsize=13)
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Count")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff")
    ax.grid(True)

    # Box-plot
    ax = axes[1]
    bp = ax.boxplot(
        [ok_scores.values, bad_scores.values],
        labels=["Consistent", "Mismatch"],
        patch_artist=True,
        medianprops={"color": C_GOLD, "linewidth": 2.5},
        whiskerprops={"color": "#aaaacc"},
        capprops={"color": "#aaaacc"},
        flierprops={"marker": "o", "color": "#aaaacc", "alpha": 0.5},
    )
    for patch, color in zip(bp["boxes"], [C_OK, C_FLAG]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.axhline(threshold, color=C_GOLD, lw=2, linestyle="--",
               label=f"Threshold = {threshold:.2f}")
    ax.set_title("Score Spread by True Label", fontweight="bold", fontsize=13)
    ax.set_ylabel("Cosine Similarity")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff")
    ax.grid(True, axis="y")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


def plot_per_product_scores(results_df: pd.DataFrame, threshold: float, path: str):
    df = results_df.sort_values("similarity_score").reset_index(drop=True)
    colors = [C_OK if row["true_label"] == "consistent" else C_FLAG
              for _, row in df.iterrows()]
    hatches = ["" if row["is_correct"] else "////" for _, row in df.iterrows()]

    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor("#0f0f1a")

    bars = ax.barh(range(len(df)), df["similarity_score"],
                   color=colors, edgecolor="#0f0f1a", height=0.7)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)

    ax.axvline(threshold, color=C_GOLD, lw=2.5, linestyle="--",
               label=f"Threshold = {threshold:.2f}")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(
        [f"{r.product_id}: {r.title[:38]}..." for r in df.itertuples()],
        fontsize=8
    )
    ax.set_title("Per-Product Similarity Scores  (hatch = misclassified)",
                 fontweight="bold", fontsize=13)
    ax.set_xlabel("Cosine Similarity Score")

    ok_patch   = mpatches.Patch(color=C_OK,   label="True label: Consistent")
    flag_patch = mpatches.Patch(color=C_FLAG,  label="True label: Mismatch")
    ax.legend(handles=[ok_patch, flag_patch,
                        plt.Line2D([0],[0], color=C_GOLD, lw=2.5, linestyle="--",
                                   label=f"Threshold = {threshold:.2f}")],
              facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff", fontsize=9)
    ax.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main Evaluation Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main():
    sep = "=" * 65

    print(sep)
    print("   🔍  MULTIMODAL PRODUCT INCONSISTENCY DETECTOR")
    print("        Accuracy Evaluation Pipeline")
    print(sep)

    # ── 1. Load model ─────────────────────────────────────────────────────
    print("\n[1/6] Loading CLIP encoder…")
    encoder = CLIPEncoder(model_name="openai/clip-vit-base-patch32")

    # ── 2. Fetch images ───────────────────────────────────────────────────
    print(f"\n[2/6] Fetching {len(TEST_CATALOG)} product images…")
    df = pd.DataFrame(TEST_CATALOG)
    pil_images = [fetch_image(url) for url in tqdm(df["image_url"], ncols=70)]
    df["pil_image"] = pil_images

    # ── 3. Extract embeddings ─────────────────────────────────────────────
    print("\n[3/6] Extracting CLIP embeddings…")
    t0 = time.time()

    # encode_images expects List[PIL.Image | str]  → (N, 512)
    # encode_texts  expects List[str]              → (N, 512)
    image_embeddings = encoder.encode_images(df["pil_image"].tolist())
    text_embeddings  = encoder.encode_texts(df["title"].tolist())

    elapsed = time.time() - t0
    print(f"   Image embeddings : {image_embeddings.shape}")
    print(f"   Text  embeddings : {text_embeddings.shape}")
    print(f"   Elapsed          : {elapsed:.1f}s")

    # ── 4. Compute similarities & run triage ──────────────────────────────
    print(f"\n[4/6] Computing cosine similarities (threshold = {DEFAULT_THRESHOLD})…")

    # cosine_similarity_pairwise(img (N,D), txt (N,D)) → (N,) float32
    scores = cosine_similarity_pairwise(image_embeddings, text_embeddings)
    df["similarity_score"] = scores

    triage = ProductTriageSystem(threshold=DEFAULT_THRESHOLD)
    results_df = triage.flag_listings(
        product_ids      = df["product_id"].tolist(),
        titles           = df["title"].tolist(),
        image_embeddings = image_embeddings,
        text_embeddings  = text_embeddings,
        true_labels      = df["label"].tolist(),
    )

    # ── 5. Compute all metrics ────────────────────────────────────────────
    print("\n[5/6] Computing evaluation metrics…")

    true_labels = results_df["true_label"].tolist()
    pred_labels = results_df["predicted_label"].tolist()
    sim_scores  = results_df["similarity_score"].values

    # Binary encoding: mismatch=1, consistent=0  (mismatch is the "positive" class)
    true_binary = np.array([1 if l == "mismatch" else 0 for l in true_labels])
    pred_binary = np.array([1 if l == "mismatch" else 0 for l in pred_labels])

    acc       = accuracy_score(true_binary, pred_binary)
    prec      = precision_score(true_binary, pred_binary, zero_division=0)
    rec       = recall_score(true_binary, pred_binary, zero_division=0)
    f1        = f1_score(true_binary, pred_binary, zero_division=0)
    auc, ap   = 0.0, 0.0
    try:
        auc = roc_auc_score(true_binary, -sim_scores)   # invert: lower score = mismatch
        ap  = average_precision_score(true_binary, -sim_scores)
    except Exception:
        pass

    # Threshold sweep (0.10 → 0.60, 100 steps)
    thresholds = np.linspace(0.10, 0.60, 100)
    sweep_df   = sweep_thresholds(sim_scores, true_binary, thresholds)
    best_row   = sweep_df.loc[sweep_df["f1"].idxmax()]
    best_thresh  = float(best_row["threshold"])
    best_f1      = float(best_row["f1"])
    best_acc     = float(best_row["accuracy"])

    # ── 6. Print report ───────────────────────────────────────────────────
    print(f"\n{sep}")
    print("   📋  EVALUATION RESULTS")
    print(sep)
    print(f"\n   Dataset          : {len(results_df)} products "
          f"({(true_binary==0).sum()} consistent / {(true_binary==1).sum()} mismatch)")
    print(f"   Default threshold: {DEFAULT_THRESHOLD}")
    print()
    print(f"   ┌────────────────────────────────────┐")
    print(f"   │  Accuracy          : {acc*100:6.2f} %      │")
    print(f"   │  Precision         : {prec*100:6.2f} %      │")
    print(f"   │  Recall            : {rec*100:6.2f} %      │")
    print(f"   │  F1 Score          : {f1*100:6.2f} %      │")
    print(f"   │  ROC-AUC           : {auc:6.4f}        │")
    print(f"   │  Avg. Precision    : {ap:6.4f}        │")
    print(f"   └────────────────────────────────────┘")
    print(f"\n   Optimal threshold  : {best_thresh:.4f}")
    print(f"   Optimal F1 Score   : {best_f1*100:.2f} %")
    print(f"   Optimal Accuracy   : {best_acc*100:.2f} %")
    print()
    print("   Classification Report (default threshold):")
    print("   " + "-"*46)
    report = classification_report(true_labels, pred_labels,
                                   target_names=["consistent", "mismatch"])
    for line in report.splitlines():
        print("   " + line)

    print("\n   Per-Product Scores:")
    print("   " + "-"*78)
    print(f"   {'ID':>4}  {'Score':>7}  {'Pred':12}  {'True':12}  {'✓?':>4}  Title")
    print("   " + "-"*78)
    for _, row in results_df.sort_values("product_id").iterrows():
        tick = "✅" if row["is_correct"] else "❌"
        print(f"   {row['product_id']:>4}  {row['similarity_score']:>7.4f}  "
              f"{row['predicted_label']:12}  {row['true_label']:12}  {tick:>4}  "
              f"{str(row['title'])[:40]}")

    # ── 7. Save outputs ───────────────────────────────────────────────────
    print(f"\n[6/6] Saving outputs to '{OUTPUT_DIR}/'…")

    # CSV
    csv_path = os.path.join(OUTPUT_DIR, "eval_results.csv")
    results_df.drop(columns=["pil_image"] if "pil_image" in results_df.columns else [],
                    errors="ignore").to_csv(csv_path, index=False)
    print(f"  → {csv_path}")

    # Text report
    txt_path = os.path.join(OUTPUT_DIR, "accuracy_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("MULTIMODAL PRODUCT INCONSISTENCY DETECTOR — EVALUATION REPORT\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Total products  : {len(results_df)}\n")
        f.write(f"Consistent      : {int((true_binary==0).sum())}\n")
        f.write(f"Mismatch        : {int((true_binary==1).sum())}\n")
        f.write(f"Threshold used  : {DEFAULT_THRESHOLD}\n\n")
        f.write(f"Accuracy        : {acc*100:.2f}%\n")
        f.write(f"Precision       : {prec*100:.2f}%\n")
        f.write(f"Recall          : {rec*100:.2f}%\n")
        f.write(f"F1 Score        : {f1*100:.2f}%\n")
        f.write(f"ROC-AUC         : {auc:.4f}\n")
        f.write(f"Avg. Precision  : {ap:.4f}\n\n")
        f.write(f"Optimal threshold : {best_thresh:.4f}\n")
        f.write(f"Optimal F1        : {best_f1*100:.2f}%\n")
        f.write(f"Optimal Accuracy  : {best_acc*100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report + "\n\n")
        f.write("Threshold Sweep (top 10 by F1):\n")
        f.write(sweep_df.nlargest(10, "f1").to_string(index=False) + "\n")
    print(f"  → {txt_path}")

    # Plots
    plot_confusion_matrix(
        results_df, DEFAULT_THRESHOLD,
        os.path.join(OUTPUT_DIR, "eval_confusion_matrix.png")
    )
    auc, ap = plot_roc_curve(
        true_binary, sim_scores,
        os.path.join(OUTPUT_DIR, "eval_roc_curve.png")
    )
    plot_threshold_sweep(
        sweep_df, best_thresh,
        os.path.join(OUTPUT_DIR, "eval_threshold_sweep.png")
    )
    plot_score_distribution(
        results_df, DEFAULT_THRESHOLD,
        os.path.join(OUTPUT_DIR, "eval_score_distribution.png")
    )
    plot_per_product_scores(
        results_df, DEFAULT_THRESHOLD,
        os.path.join(OUTPUT_DIR, "eval_per_product.png")
    )

    print(f"\n{sep}")
    print(f"   ✅  Evaluation complete!")
    print(f"   Accuracy  = {acc*100:.1f}%  |  F1 = {f1*100:.1f}%  |  AUC = {auc:.3f}")
    print(f"   All outputs saved to '{OUTPUT_DIR}/'")
    print(sep)


if __name__ == "__main__":
    main()
