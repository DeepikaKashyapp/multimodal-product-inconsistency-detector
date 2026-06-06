"""
clip_encoder.py
---------------
CLIP Dual-Encoder: Extracts image and text embeddings using a pre-trained
CLIP model safely handling BaseModelOutputWithPooling token outputs.
"""

import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import List, Union
import requests
from io import BytesIO


class CLIPEncoder:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[CLIPEncoder] Loading '{model_name}' on {self.device}...")

        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        print(f"[CLIPEncoder] Model ready ✓")

    def _load_image(self, image: Union[Image.Image, str]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        elif isinstance(image, str):
            try:
                response = requests.get(image, timeout=10)
                response.raise_for_status()
                return Image.open(BytesIO(response.content)).convert("RGB")
            except Exception as e:
                print(f"[CLIPEncoder] Error loading URL: {e}")
                return None
        return None

    def encode_images(self, images: List[Union[Image.Image, str]], batch_size: int = 32) -> np.ndarray:
        """
        Encode a list of images into L2-normalised embeddings.

        Args:
            images: List of PIL Images or image URL strings.
            batch_size: Batch size for inference.

        Returns:
            np.ndarray of shape (N, embedding_dim), dtype float32.
        """
        pil_images = [self._load_image(img) for img in images]
        all_embeddings = []

        for i in range(0, len(pil_images), batch_size):
            batch = pil_images[i: i + batch_size]
            valid_batch = [img for img in batch if img is not None]

            if not valid_batch:
                continue

            # Pass only pixel_values — the sole key get_image_features accepts.
            # Spreading the full processor dict can trigger unexpected return types
            # in some transformers versions.
            proc_out = self.processor(images=valid_batch, return_tensors="pt", padding=True)
            pixel_values = proc_out["pixel_values"].to(self.device)

            with torch.no_grad():
                outputs = self.model.get_image_features(pixel_values=pixel_values)

                # get_image_features() normally returns a plain torch.Tensor.
                # In some transformers builds it returns BaseModelOutputWithPooling;
                # the correct field on that object is .pooler_output (not .image_embeds).
                if not isinstance(outputs, torch.Tensor):
                    outputs = outputs.pooler_output

                # L2-normalise so cosine similarity == dot product
                embeddings = outputs / outputs.norm(p=2, dim=-1, keepdim=True)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings) if all_embeddings else np.array([])

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode a list of product titles into L2-normalised embeddings.

        Args:
            texts: List of product title strings.
            batch_size: Batch size for inference.

        Returns:
            np.ndarray of shape (N, embedding_dim), dtype float32.
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            proc_out = self.processor(
                text=batch, return_tensors="pt", padding=True, truncation=True
            )

            # Pass only the keys get_text_features accepts.
            # Avoids leaking image-side keys that can change the return type.
            input_ids      = proc_out["input_ids"].to(self.device)
            attention_mask = proc_out["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                # Same guard as encode_images — unwrap BaseModelOutputWithPooling
                # via .pooler_output if the return value is not a plain tensor.
                if not isinstance(outputs, torch.Tensor):
                    outputs = outputs.pooler_output

                embeddings = outputs / outputs.norm(p=2, dim=-1, keepdim=True)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings) if all_embeddings else np.array([])