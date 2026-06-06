# 🔍 Multimodal Product Inconsistency Detector

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![CLIP](https://img.shields.io/badge/Model-CLIP%20(OpenAI)-orange)](https://openai.com/research/clip)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> An automated catalog-auditing system that detects discrepancies between product titles and product images using a **Dual-Encoder CLIP framework** — helping e-commerce platforms reduce customer return rates.

---

## 📌 Problem Statement

E-commerce platforms often suffer from mismatched product listings — where the title/description does not accurately reflect the actual product image. This leads to:
- ❌ Customer confusion and dissatisfaction
- 📦 High return rates
- 💸 Revenue loss and operational overhead

This project proposes an **automated multimodal triage system** to flag such inconsistencies before they reach customers.

---

## 🏗️ Architecture Overview

```
Product Image ──► CLIP Image Encoder ──► Image Embedding (512-d)
                                                    │
                                          Cosine Similarity ──► Score → Threshold → Flag
                                                    │
Product Title ──► CLIP Text Encoder  ──► Text  Embedding (512-d)
```

### Key Components

| Component | Description |
|-----------|-------------|
| **CLIP Model** | Pre-trained `openai/clip-vit-base-patch32` via HuggingFace |
| **Image Encoder** | Extracts visual embeddings from product images |
| **Text Encoder** | Extracts textual embeddings from product titles |
| **Cosine Similarity** | Measures alignment between image & text in shared latent space |
| **Dynamic Threshold** | Auto-flags listings with similarity score below threshold |

---

## 📁 Project Structure

```
multimodal-product-inconsistency-detector/
│
├── 📓 Multimodal_Product_Inconsistency_Detector.ipynb   # Main Colab Notebook
├── 📄 src/
│   ├── clip_encoder.py          # CLIP embedding extractor
│   ├── similarity.py            # Cosine similarity & thresholding
│   ├── dataset.py               # Dataset loader & sample generator
│   └── visualizer.py            # Result visualization utilities
├── 📄 data/
│   └── sample_catalog.json      # Sample product catalog (title + image URL)
├── 📄 outputs/
│   └── .gitkeep                 # Placeholder for output reports
├── requirements.txt             # Python dependencies
├── config.yaml                  # Configurable hyperparameters
└── README.md                    # Project documentation
```

---

## 🚀 Getting Started

### Option 1: Google Colab (Recommended)

1. Open the notebook: `Multimodal_Product_Inconsistency_Detector.ipynb`
2. Upload to [Google Colab](https://colab.research.google.com/)
3. Run all cells — all dependencies install automatically!

### Option 2: Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/multimodal-product-inconsistency-detector.git
cd multimodal-product-inconsistency-detector

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter Notebook
jupyter notebook Multimodal_Product_Inconsistency_Detector.ipynb
```

---

## 📊 Results & Metrics

The system outputs:
- **Similarity Score** (0 to 1) for each product listing
- **Flag Status**: ✅ Consistent | ⚠️ Mismatched
- **Visual Dashboard** with annotated product cards
- **CSV Report** of all flagged items

---

## 🔧 Configuration

Edit `config.yaml` to tune the system:

```yaml
model_name: "openai/clip-vit-base-patch32"
similarity_threshold: 0.25   # Lower = more sensitive
batch_size: 32
device: "cuda"               # or "cpu"
```

---

## 📈 Future Enhancements

- [ ] Fine-tune CLIP on domain-specific e-commerce data
- [ ] Add multilingual product title support
- [ ] Build a REST API for real-time catalog auditing
- [ ] Integrate with Shopify / Amazon Seller Central APIs
- [ ] Dashboard with human-review queue

---

## 📚 References

- [CLIP Paper (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)
- [HuggingFace CLIP Documentation](https://huggingface.co/openai/clip-vit-base-patch32)
- [OpenAI CLIP GitHub](https://github.com/openai/CLIP)

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<p align="center">Made with ❤️ using OpenAI CLIP & HuggingFace Transformers</p>
