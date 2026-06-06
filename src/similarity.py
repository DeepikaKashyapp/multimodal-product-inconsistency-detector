"""
similarity.py
-------------
Vector Similarity Mapping & Automated Triage System.

Calculates cosine similarity between image and text embeddings,
and applies a dynamic thresholding mechanism to flag mismatches.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from sklearn.metrics import classification_report, confusion_matrix


# ─────────────────────────────────────────────────────────────
#  Core Similarity Functions
# ─────────────────────────────────────────────────────────────

def cosine_similarity_pairwise(image_embeddings: np.ndarray,
                                text_embeddings: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity between image and text embeddings.
    Assumes embeddings are L2-normalized (output of CLIPEncoder).

    Args:
        image_embeddings: (N, D) array of normalized image embeddings.
        text_embeddings:  (N, D) array of normalized text embeddings.

    Returns:
        (N,) array of cosine similarity scores in range [-1, 1].
    """
    assert image_embeddings.shape == text_embeddings.shape, \
        "Image and text embeddings must have the same shape."
    # Dot product of normalized vectors = cosine similarity
    similarities = np.sum(image_embeddings * text_embeddings, axis=1)
    return similarities.astype(np.float32)


def compute_similarity_matrix(image_embeddings: np.ndarray,
                               text_embeddings: np.ndarray) -> np.ndarray:
    """
    Compute the full NxM similarity matrix (useful for retrieval analysis).

    Returns:
        (N, M) cosine similarity matrix.
    """
    return image_embeddings @ text_embeddings.T


# ─────────────────────────────────────────────────────────────
#  Dynamic Thresholding & Triage
# ─────────────────────────────────────────────────────────────

class ProductTriageSystem:
    """
    Automated triage system that flags product listings as
    'consistent' or 'mismatched' based on CLIP similarity scores.
    """

    def __init__(self, threshold: float = 0.25):
        """
        Args:
            threshold: Similarity score below which a listing is flagged.
                       Higher values = stricter, more listings flagged.
        """
        self.threshold = threshold
        self.results_df: Optional[pd.DataFrame] = None

    def flag_listings(self,
                      product_ids: List[str],
                      titles: List[str],
                      image_embeddings: np.ndarray,
                      text_embeddings: np.ndarray,
                      true_labels: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Score all listings and apply thresholding to flag mismatches.

        Args:
            product_ids:       List of product identifiers.
            titles:            List of product title strings.
            image_embeddings:  (N, D) normalized image embeddings.
            text_embeddings:   (N, D) normalized text embeddings.
            true_labels:       Optional ground truth labels for evaluation.

        Returns:
            DataFrame with columns: product_id, title, similarity_score,
            predicted_label, [true_label, is_correct].
        """
        scores = cosine_similarity_pairwise(image_embeddings, text_embeddings)
        predicted_labels = [
            "consistent" if s >= self.threshold else "mismatch"
            for s in scores
        ]

        df = pd.DataFrame({
            "product_id":       product_ids,
            "title":            titles,
            "similarity_score": scores,
            "predicted_label":  predicted_labels,
            "flag":             ["✅ OK" if l == "consistent" else "⚠️ FLAGGED"
                                 for l in predicted_labels],
        })

        if true_labels is not None:
            df["true_label"] = true_labels
            df["is_correct"] = df["predicted_label"] == df["true_label"]

        df = df.sort_values("similarity_score", ascending=True).reset_index(drop=True)
        self.results_df = df
        return df

    def get_flagged(self) -> pd.DataFrame:
        """Return only flagged (mismatched) listings."""
        if self.results_df is None:
            raise RuntimeError("Run flag_listings() first.")
        return self.results_df[self.results_df["predicted_label"] == "mismatch"]

    def get_summary_stats(self) -> Dict:
        """Compute summary statistics over all evaluated listings."""
        if self.results_df is None:
            raise RuntimeError("Run flag_listings() first.")
        df = self.results_df
        total = len(df)
        flagged = (df["predicted_label"] == "mismatch").sum()
        stats = {
            "total_listings":    total,
            "flagged_count":     int(flagged),
            "consistent_count":  int(total - flagged),
            "flag_rate":         round(float(flagged / total * 100), 2),
            "mean_similarity":   round(float(df["similarity_score"].mean()), 4),
            "std_similarity":    round(float(df["similarity_score"].std()), 4),
            "min_similarity":    round(float(df["similarity_score"].min()), 4),
            "max_similarity":    round(float(df["similarity_score"].max()), 4),
        }
        return stats

    def evaluate(self) -> str:
        """Print classification report if ground-truth labels are available."""
        if self.results_df is None or "true_label" not in self.results_df.columns:
            return "No ground-truth labels available for evaluation."
        report = classification_report(
            self.results_df["true_label"],
            self.results_df["predicted_label"],
            target_names=["consistent", "mismatch"]
        )
        return report

    def find_optimal_threshold(self,
                                image_embeddings: np.ndarray,
                                text_embeddings: np.ndarray,
                                true_labels: List[str],
                                thresholds: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """
        Grid-search to find the threshold maximizing F1 score.

        Returns:
            (best_threshold, best_f1_score)
        """
        from sklearn.metrics import f1_score

        if thresholds is None:
            thresholds = np.linspace(0.10, 0.50, 50)

        scores = cosine_similarity_pairwise(image_embeddings, text_embeddings)
        binary_true = [1 if l == "mismatch" else 0 for l in true_labels]

        best_thresh, best_f1 = 0.25, 0.0
        for t in thresholds:
            preds = [1 if s < t else 0 for s in scores]
            f1 = f1_score(binary_true, preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_thresh = f1, t

        print(f"[Triage] Optimal threshold: {best_thresh:.4f} | F1: {best_f1:.4f}")
        self.threshold = best_thresh
        return best_thresh, best_f1
