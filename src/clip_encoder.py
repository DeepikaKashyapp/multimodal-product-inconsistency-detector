"""
clip_encoder.py
---------------
CLIP Dual-Encoder: Extracts image and text embeddings using a pre-trained
CLIP model (openai/clip-vit-base-patch32) via HuggingFace Transformers.
"""

import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import List, Union
import requests
from io import BytesIO


class CLIPEncoder:
    """
    Dual-Encoder wrapper around HuggingFace CLIP model.
    Encodes both product images and text titles into a shared latent space.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = None):
        """
        Initialize the CLIP encoder.

        Args:
            model_name: HuggingFace model identifier for CLIP.
            device: 'cuda' or 'cpu'. Auto-detects if None.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[CLIPEncoder] Loading '{model_name}' on {self.device}...")

        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

        print(f"[CLIPEncoder] Model ready ✓")

    # ------------------------------------------------------------------
    # Image Encoding
    # ------------------------------------------------------------------

    def encode_images(self, images: List[Union[Image.Image, str]], batch_size: int = 32) -> np.ndarray:
        """
        Encode a list of images into normalized embeddings.

        Args:
            images: List of PIL Images or image URLs.
            batch_size: Batch size for processing.

        Returns:
            Numpy array of shape (N, embedding_dim).
        """
        pil_images = [self._load_image(img) for img in images]
        all_embeddings = []

        for i in range(0, len(pil_images), batch_size):
            batch = pil_images[i: i + batch_size]
            valid_batch = [img for img in batch if img is not None]

            if not valid_batch:
                continue

            inputs = self.processor(images=valid_batch, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                embeddings = self.model.get_image_features(**inputs)
                # L2-normalize embeddings
                embeddings = embeddings / embeddings.norm(p=2, dim=-1, keepdim=True)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings) if all_embeddings else np.array([])

    # ------------------------------------------------------------------
    # Text Encoding
    # ------------------------------------------------------------------

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode a list of product titles/descriptions into normalized embeddings.

        Args:
            texts: List of product title strings.
            batch_size: Batch size for processing.

        Returns:
            Numpy array of shape (N, embedding_dim).
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            inputs = self.processor(
                text=batch, return_tensors="pt", padding=True, truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                embeddings = self.model.get_text_features(**inputs)
                embeddings = embeddings / embeddings.norm(p=2, dim=-1, keepdim=True)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings) if all_embeddings else np.array([])

    # ------------------------------------------------------------------
    # Helper: Image Loader
    # ------------------------------------------------------------------

    def _load_image(self, image: Union[Image.Image, str]) -> Image.Image:
        """Load a PIL image from a PIL object or a URL string."""
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        elif isinstance(image, str):
            try:
                response = requests.get(image, timeout=10)
                response.raise_for_status()
                return Image.open(BytesIO(response.content)).convert("RGB")
            except Exception as e:
                print(f"[CLIPEncoder] Warning: Could not load image from URL: {image}. Error: {e}")
                return None
        return None
