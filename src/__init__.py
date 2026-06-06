"""
Multimodal Product Inconsistency Detector
==========================================
A CLIP-based dual-encoder system for auditing e-commerce product catalogs.
"""

from .clip_encoder import CLIPEncoder
from .similarity import ProductTriageSystem, cosine_similarity_pairwise
from .dataset import load_catalog, generate_mock_catalog, fetch_images
from .visualizer import (
    plot_score_distribution,
    plot_product_cards,
    plot_confusion_matrix,
    plot_summary_dashboard,
)

__version__ = "1.0.0"
__author__ = "Multimodal AI Lab"

__all__ = [
    "CLIPEncoder",
    "ProductTriageSystem",
    "cosine_similarity_pairwise",
    "load_catalog",
    "generate_mock_catalog",
    "fetch_images",
    "plot_score_distribution",
    "plot_product_cards",
    "plot_confusion_matrix",
    "plot_summary_dashboard",
]
