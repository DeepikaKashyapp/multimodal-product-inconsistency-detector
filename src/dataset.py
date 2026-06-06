"""
dataset.py
----------
Dataset utilities for the Product Inconsistency Detector.
Loads product catalog, handles image fetching, and provides
a mock dataset generator for experimentation without real data.
"""

import json
import os
import numpy as np
import pandas as pd
import requests
from PIL import Image
from io import BytesIO
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────
#  Catalog Loader
# ─────────────────────────────────────────────────────────────

def load_catalog(catalog_path: str) -> pd.DataFrame:
    """
    Load a product catalog JSON file into a DataFrame.

    Expected JSON format:
        [{"product_id": "P001", "title": "...", "image_url": "...", "category": "...", "label": "..."}, ...]

    Args:
        catalog_path: Path to the JSON catalog file.

    Returns:
        DataFrame with product catalog data.
    """
    with open(catalog_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    print(f"[Dataset] Loaded {len(df)} products from '{catalog_path}'")
    return df


def fetch_images(image_urls: List[str], timeout: int = 10) -> List[Optional[Image.Image]]:
    """
    Fetch PIL images from a list of URLs.

    Args:
        image_urls: List of image URLs.
        timeout: HTTP request timeout in seconds.

    Returns:
        List of PIL Images (or None for failed fetches).
    """
    images = []
    for url in tqdm(image_urls, desc="Fetching images"):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content)).convert("RGB")
            images.append(img)
        except Exception as e:
            print(f"  ⚠ Failed to load: {url[:60]}... | {e}")
            images.append(None)
    return images


# ─────────────────────────────────────────────────────────────
#  Mock Dataset Generator (for zero-data experimentation)
# ─────────────────────────────────────────────────────────────

MOCK_PRODUCTS = [
    # Consistent pairs
    {"title": "Red Running Sneakers - Lightweight Athletic Shoes for Men",
     "image_url": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=300", "label": "consistent"},
    {"title": "Wireless Bluetooth Headphones with Active Noise Cancellation",
     "image_url": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=300", "label": "consistent"},
    {"title": "Yoga Mat Non-Slip 6mm Thick for Exercise and Pilates",
     "image_url": "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=300", "label": "consistent"},
    {"title": "Mechanical RGB Keyboard Tenkeyless for Gaming",
     "image_url": "https://images.unsplash.com/photo-1587829741301-dc798b83add3?w=300", "label": "consistent"},
    {"title": "Ceramic Indoor Planter - Modern Minimalist Design",
     "image_url": "https://images.unsplash.com/photo-1485955900006-10f4d324d411?w=300", "label": "consistent"},
    {"title": "Laptop Computer with 15 inch Screen Intel Core i7",
     "image_url": "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=300", "label": "consistent"},
    # Mismatched pairs
    {"title": "Stainless Steel Coffee Mug - 16oz Insulated Travel Cup",
     "image_url": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=300", "label": "mismatch"},
    {"title": "Men's Leather Bifold Wallet - RFID Blocking Slim Design",
     "image_url": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=300", "label": "mismatch"},
    {"title": "Women's Polarized Cat Eye Sunglasses UV400",
     "image_url": "https://images.unsplash.com/photo-1544367567-0f2fcb009e0b?w=300", "label": "mismatch"},
    {"title": "Luxury Floral Perfume Bottle - 100ml Eau de Parfum",
     "image_url": "https://images.unsplash.com/photo-1587829741301-dc798b83add3?w=300", "label": "mismatch"},
]


def generate_mock_catalog(n_consistent: int = 20, n_mismatch: int = 10) -> pd.DataFrame:
    """
    Generate a synthetic product catalog with controlled consistent/mismatch splits.

    Args:
        n_consistent: Number of consistent (well-matched) product entries.
        n_mismatch:   Number of mismatched product entries.

    Returns:
        DataFrame with columns: product_id, title, image_url, label.
    """
    consistent_templates = [p for p in MOCK_PRODUCTS if p["label"] == "consistent"]
    mismatch_templates   = [p for p in MOCK_PRODUCTS if p["label"] == "mismatch"]

    rows = []
    for i in range(n_consistent):
        base = consistent_templates[i % len(consistent_templates)]
        rows.append({
            "product_id": f"C{i+1:03d}",
            "title":      base["title"],
            "image_url":  base["image_url"],
            "label":      "consistent"
        })
    for i in range(n_mismatch):
        base = mismatch_templates[i % len(mismatch_templates)]
        rows.append({
            "product_id": f"M{i+1:03d}",
            "title":      base["title"],
            "image_url":  base["image_url"],
            "label":      "mismatch"
        })

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[Dataset] Generated {len(df)} mock products ({n_consistent} consistent, {n_mismatch} mismatch)")
    return df


def split_catalog(df: pd.DataFrame, test_size: float = 0.2,
                  random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split catalog into train/test sets."""
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df.get("label")
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
