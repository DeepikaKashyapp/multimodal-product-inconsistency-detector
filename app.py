"""
app.py
------
Streamlit web application for the Multimodal Product Inconsistency Detector.

Run with:
    streamlit run app.py

Key integration notes:
  - CLIPEncoder.encode_images() expects List[PIL.Image | str]  → returns np.ndarray (N, 512)
  - CLIPEncoder.encode_texts()  expects List[str]              → returns np.ndarray (N, 512)
  - cosine_similarity_pairwise() expects two (N, D) arrays with identical shapes
    and returns (N,) float32 via element-wise dot-product of L2-normalised vectors.
  - For single-product inference the Streamlit inputs (one PIL image, one title string)
    are wrapped into single-element lists so the encoders produce (1, 512) arrays.
    Both arrays share the same shape, satisfying the assert inside cosine_similarity_pairwise.
    The scalar score is then extracted as float(scores[0]).
"""

import sys
import os

# ── Ensure `src/` is importable regardless of cwd ────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import io
import numpy as np
import streamlit as st
from PIL import Image

from clip_encoder import CLIPEncoder
from similarity import cosine_similarity_pairwise

# ─────────────────────────────────────────────────────────────────────────────
#  Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Product Inconsistency Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS — dark premium theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── App background ── */
    .stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 60%, #16213e 100%); }

    /* ── Header banner ── */
    .hero-banner {
        background: linear-gradient(135deg, #6c63ff 0%, #3b82f6 50%, #06b6d4 100%);
        border-radius: 16px;
        padding: 32px 40px;
        margin-bottom: 28px;
        box-shadow: 0 8px 32px rgba(108,99,255,0.35);
    }
    .hero-banner h1 { color: #fff; font-size: 2rem; font-weight: 700; margin: 0; }
    .hero-banner p  { color: rgba(255,255,255,0.85); font-size: 1rem; margin: 8px 0 0; }

    /* ── Score card ── */
    .score-card {
        border-radius: 14px;
        padding: 28px 32px;
        text-align: center;
        font-weight: 700;
        font-size: 1.1rem;
        margin-top: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
    .score-ok   { background: linear-gradient(135deg,#065f46,#059669); color:#d1fae5; border:2px solid #34d399; }
    .score-flag { background: linear-gradient(135deg,#7f1d1d,#dc2626); color:#fee2e2; border:2px solid #f87171; }

    /* ── Metric box ── */
    .metric-box {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        backdrop-filter: blur(8px);
    }
    .metric-box .label { color:#9ca3af; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; }
    .metric-box .value { color:#f9fafb; font-size:1.6rem; font-weight:700; margin-top:4px; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] { background: rgba(15,15,26,0.95) !important; }
    section[data-testid="stSidebar"] .stSlider label { color: #e0e0ff; }

    /* ── Divider ── */
    hr { border-color: rgba(255,255,255,0.08); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Model Loading  (cached so it only loads once per session)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⏳ Loading CLIP model (first run only)…")
def load_encoder() -> CLIPEncoder:
    """
    Instantiate and cache the CLIPEncoder.
    CLIPEncoder.__init__ handles device selection (CUDA / CPU) automatically.
    """
    return CLIPEncoder(model_name="openai/clip-vit-base-patch32")


encoder = load_encoder()


# ─────────────────────────────────────────────────────────────────────────────
#  Core inference helper
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(pil_image: Image.Image, title: str, threshold: float) -> dict:
    """
    Run single-product inconsistency detection.

    Integration contract
    --------------------
    encode_images() signature : (images: List[PIL.Image | str], batch_size=32) -> np.ndarray shape (N, 512)
    encode_texts()  signature : (texts:  List[str],            batch_size=32) -> np.ndarray shape (N, 512)
    cosine_similarity_pairwise() signature : (image_embeddings: (N,D), text_embeddings: (N,D)) -> (N,) float32
        - asserts image_embeddings.shape == text_embeddings.shape
        - returns element-wise dot product of L2-normalised vectors

    For a single product we wrap inputs in single-element lists → (1, 512) each.
    The assert passes because both arrays are (1, 512).
    We extract the scalar with float(scores[0]).
    """
    # ── Step 1: Wrap single inputs into lists ─────────────────────────────
    #   encode_images expects List[PIL.Image | str]  →  [pil_image]
    #   encode_texts  expects List[str]              →  [title]
    image_list: list = [pil_image]   # shape after encode: (1, 512)
    text_list:  list = [title]        # shape after encode: (1, 512)

    # ── Step 2: Extract embeddings via CLIPEncoder ────────────────────────
    #   Both return np.ndarray of shape (1, 512), L2-normalised
    image_embeddings: np.ndarray = encoder.encode_images(image_list)   # (1, 512)
    text_embeddings:  np.ndarray = encoder.encode_texts(text_list)     # (1, 512)

    # ── Step 3: Safety checks before passing to cosine_similarity_pairwise ──
    #   The function asserts both arrays have identical shape.
    #   Verify we got valid (1, 512) arrays — guard against empty returns.
    if image_embeddings.ndim != 2 or image_embeddings.shape[0] == 0:
        raise ValueError(
            f"encode_images returned unexpected shape: {image_embeddings.shape}. "
            "Ensure the uploaded image is a valid RGB file."
        )
    if text_embeddings.ndim != 2 or text_embeddings.shape[0] == 0:
        raise ValueError(
            f"encode_texts returned unexpected shape: {text_embeddings.shape}. "
            "Ensure the product title is non-empty."
        )
    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError(
            f"Shape mismatch: image {image_embeddings.shape} vs text {text_embeddings.shape}. "
            "Both must be (N, D)."
        )

    # ── Step 4: Compute pairwise cosine similarity ────────────────────────
    #   cosine_similarity_pairwise((1,512), (1,512)) → np.ndarray shape (1,) dtype float32
    scores: np.ndarray = cosine_similarity_pairwise(image_embeddings, text_embeddings)
    # scores[0] is the scalar similarity for this single product
    score: float = float(scores[0])

    # ── Step 5: Apply threshold and produce verdict ───────────────────────
    is_consistent: bool  = score >= threshold
    label:         str   = "consistent" if is_consistent else "mismatch"
    flag:          str   = "✅ CONSISTENT" if is_consistent else "⚠️ MISMATCH — Flag for Review"
    confidence:    float = round(score * 100, 2)

    return {
        "score":         score,
        "label":         label,
        "flag":          flag,
        "is_consistent": is_consistent,
        "confidence":    confidence,
        "threshold":     threshold,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar — controls
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    threshold = st.slider(
        label="Similarity Threshold",
        min_value=0.10,
        max_value=0.50,
        value=0.25,
        step=0.01,
        help=(
            "Listings with a score **below** this value are flagged as mismatched. "
            "Higher = stricter."
        ),
    )

    st.markdown("---")
    st.markdown("### 📐 How it works")
    st.markdown(
        """
        1. **CLIP Image Encoder** → 512-d embedding  
        2. **CLIP Text Encoder** → 512-d embedding  
        3. **Cosine Similarity** in shared latent space  
        4. Score < threshold → 🚩 Flagged
        """
    )
    st.markdown("---")
    st.caption("Model: `openai/clip-vit-base-patch32`")
    st.caption("Built with 🤗 HuggingFace Transformers")


# ─────────────────────────────────────────────────────────────────────────────
#  Hero Banner
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
        <h1>🔍 Multimodal Product Inconsistency Detector</h1>
        <p>
            Detect mismatches between product images and titles using
            OpenAI CLIP's dual-encoder architecture.
            Reduce customer return rates with automated catalog auditing.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Input Section
# ─────────────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("### 🖼️ Product Image")
    uploaded_file = st.file_uploader(
        label="Upload a product image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    # Streamlit gives us a UploadedFile; decode it into a PIL Image (RGB)
    pil_image = None
    if uploaded_file is not None:
        pil_image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
        st.image(pil_image, use_column_width=True, caption="Uploaded product image")

with col_right:
    st.markdown("### 📝 Product Title")
    title: str = st.text_area(
        label="Enter the product title or description",
        placeholder="e.g. Red Running Sneakers – Lightweight Athletic Shoes for Men",
        height=120,
        label_visibility="collapsed",
    )

    st.markdown("### 🎚️ Current Threshold")
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="label">Similarity Threshold</div>
            <div class="value">{threshold:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  Analyse Button
# ─────────────────────────────────────────────────────────────────────────────
analyse_btn = st.button(
    "🔍 Analyse Product Listing",
    type="primary",
    use_container_width=True,
    disabled=(pil_image is None or not title.strip()),
)

# ─────────────────────────────────────────────────────────────────────────────
#  Results Section
# ─────────────────────────────────────────────────────────────────────────────
if analyse_btn:
    if pil_image is None:
        st.error("⚠️ Please upload a product image before analysing.")
    elif not title.strip():
        st.error("⚠️ Please enter a product title before analysing.")
    else:
        with st.spinner("🧠 Running CLIP dual-encoder inference…"):
            try:
                result = run_inference(
                    pil_image=pil_image,
                    title=title.strip(),
                    threshold=threshold,
                )
            except ValueError as exc:
                st.error(f"❌ Inference error: {exc}")
                st.stop()
            except Exception as exc:
                st.error(f"❌ Unexpected error: {exc}")
                st.stop()

        # ── Score card ────────────────────────────────────────────────────
        score      = result["score"]
        label      = result["label"]
        flag       = result["flag"]
        is_ok      = result["is_consistent"]
        card_class = "score-ok" if is_ok else "score-flag"

        st.markdown(
            f"""
            <div class="score-card {card_class}">
                <div style="font-size:2.2rem; margin-bottom:6px;">
                    {"✅" if is_ok else "⚠️"}
                </div>
                <div style="font-size:1.4rem;">{flag}</div>
                <div style="font-size:0.9rem; margin-top:8px; opacity:0.85;">
                    Cosine Similarity Score: <strong>{score:.4f}</strong>
                    &nbsp;|&nbsp; Threshold: <strong>{threshold:.2f}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")

        # ── Metric row ────────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="label">Similarity Score</div>
                    <div class="value">{score:.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="label">Verdict</div>
                    <div class="value" style="font-size:1.2rem;">
                        {"✅ OK" if is_ok else "⚠️ FLAGGED"}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            bar_pct   = max(0, min(100, int(score * 100)))
            bar_color = "#34d399" if is_ok else "#f87171"
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="label">Score Bar</div>
                    <div style="margin-top:10px; background:rgba(255,255,255,0.1);
                                border-radius:999px; height:14px; overflow:hidden;">
                        <div style="width:{bar_pct}%; height:100%;
                                    background:{bar_color}; border-radius:999px;"></div>
                    </div>
                    <div style="color:{bar_color}; font-size:0.85rem; margin-top:6px;">
                        {bar_pct}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m4:
            delta      = score - threshold
            delta_sign = "+" if delta >= 0 else ""
            delta_color = "#34d399" if delta >= 0 else "#f87171"
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="label">Δ from Threshold</div>
                    <div class="value" style="color:{delta_color};">
                        {delta_sign}{delta:.4f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── Explanation expander ───────────────────────────────────────────
        st.markdown("---")
        with st.expander("📖 How was this score computed?", expanded=False):
            st.markdown(
                f"""
                **Step-by-step breakdown:**

                | Step | Details |
                |------|---------|
                | **1. Image input** | Uploaded file decoded to `PIL.Image` (RGB), wrapped as `[pil_image]` |
                | **2. Text input** | Title string wrapped as `[title]` |
                | **3. Image embedding** | `encoder.encode_images([pil_image])` → `np.ndarray` shape `(1, 512)`, L2-normalised |
                | **4. Text embedding** | `encoder.encode_texts([title])` → `np.ndarray` shape `(1, 512)`, L2-normalised |
                | **5. Cosine similarity** | `cosine_similarity_pairwise((1,512), (1,512))` → `(1,)` float32 |
                | **6. Score extraction** | `float(scores[0])` = **{score:.4f}** |
                | **7. Threshold decision** | `{score:.4f}` {"≥" if is_ok else "<"} `{threshold:.2f}` → **{label.upper()}** |
                """
            )

        with st.expander("🎛️ Score interpretation guide", expanded=False):
            st.markdown(
                """
                | Score Range | Interpretation |
                |-------------|----------------|
                | **0.40 – 1.00** | 🟢 Strong match — semantically aligned |
                | **0.25 – 0.40** | 🟡 Moderate match — review recommended |
                | **0.10 – 0.25** | 🔴 Weak match — likely mismatch |
                | **< 0.10**      | ❌ Very poor match — almost certainly inconsistent |
                """
            )

# ─────────────────────────────────────────────────────────────────────────────
#  Empty-state hint
# ─────────────────────────────────────────────────────────────────────────────
if not analyse_btn and pil_image is None:
    st.markdown(
        """
        <div style="text-align:center; padding:48px 0; color:rgba(255,255,255,0.25);">
            <div style="font-size:3rem;">📦</div>
            <div style="font-size:1rem; margin-top:8px;">
                Upload a product image and enter a title above, then click <strong>Analyse</strong>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )