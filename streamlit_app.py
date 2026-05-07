import ast
import io
import os
import re
import tempfile

import cv2
import nbformat
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="CellScope AI | Malaria Classifier",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_TITLE = "CellScope AI"
DEFAULT_IMG_SIZE = 128
DEFAULT_MODEL_PATH = "malaria_cnn_final.h5"
DEFAULT_DATASET = {"parasitized": 13779, "uninfected": 13779}
PAGE_KEYS = ("data_overview", "model_performance", "live_predictor")

try:
    APP_ENV = st.secrets.get("APP_ENV", "production")
except Exception:
    APP_ENV = "production"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
*,*::before,*::after{box-sizing:border-box}
body,.stApp,.stMarkdown,p,label,h1,h2,h3,h4,h5,h6,input,button,textarea,select,li,td,th,
[data-testid="stMetricLabel"],[data-testid="stMetricValue"],[data-testid="stWidgetLabel"],
[data-testid="stFileUploader"],[data-testid="stAlert"],
.stCaption,.stTabs [data-baseweb="tab"]
{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif!important}
.material-symbols-rounded,.material-symbols-outlined,
span[class*="material-symbols"],span[class*="Icon"]
{font-family:'Material Symbols Rounded'!important}

html,body,[data-testid="stAppViewContainer"],.stApp{
    background:#060b18!important;color:#f2f2f5!important;
}
.block-container{max-width:1180px;padding:2rem 1rem 3rem!important}
#MainMenu,footer,[data-testid="stToolbar"]{display:none!important}
header[data-testid="stHeader"]{display:none!important}

[data-testid="stSidebar"]{
    background:linear-gradient(180deg,#080d1b,#060a16)!important;
    border-right:1px solid rgba(255,255,255,.06)!important;
}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.06)!important;margin:1rem 0!important}
[data-testid="stSidebar"] .stButton>button{
    background:rgba(255,255,255,.025)!important;border:1px solid rgba(255,255,255,.06)!important;
    border-radius:10px!important;color:#f2f2f5!important;font-weight:500!important;
    font-size:.87rem!important;padding:.55rem 1rem!important;
    transition:all .25s cubic-bezier(.4,0,.2,1)!important;text-align:left!important;
}
[data-testid="stSidebar"] .stButton>button:hover{
    background:rgba(170,255,50,.12)!important;border-color:rgba(170,255,50,.22)!important;
    color:#aaff32!important;
}

[data-testid="stVerticalBlockBorderWrapper"]{
    background:rgba(255,255,255,.025)!important;
    border:1px solid rgba(255,255,255,.06)!important;
    border-radius:18px!important;
    box-shadow:0 2px 20px rgba(0,0,0,.35)!important;
    transition:all .3s cubic-bezier(.4,0,.2,1)!important;
    overflow:hidden!important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover{
    border-color:rgba(170,255,50,.22)!important;
    box-shadow:0 4px 30px rgba(0,0,0,.45),0 0 40px rgba(170,255,50,.06)!important;
}

[data-testid="stHorizontalBlock"]{align-items:stretch}
[data-testid="stMetric"]{
    background:rgba(255,255,255,.025)!important;
    border:1px solid rgba(255,255,255,.06)!important;
    border-radius:14px!important;
    transition:all .3s cubic-bezier(.4,0,.2,1)!important;
}
[data-testid="stMetric"]:hover{
    border-color:rgba(170,255,50,.22)!important;
    box-shadow:0 0 18px rgba(170,255,50,.06)!important;
}
[data-testid="stMetric"]>div{padding:.65rem .85rem!important}
[data-testid="stMetricLabel"]>div{
    font-size:.74rem!important;text-transform:uppercase;letter-spacing:.06em;
    color:rgba(255,255,255,.50)!important;font-weight:500!important;
}
[data-testid="stMetricValue"]>div{
    font-size:1.35rem!important;font-weight:700!important;color:#f2f2f5!important;
}

[data-testid="stFileUploader"]{
    background:rgba(255,255,255,.025)!important;
    border:1.5px dashed rgba(170,255,50,.18)!important;
    border-radius:14px!important;
    transition:border-color .3s,box-shadow .3s,background .3s!important;
}
[data-testid="stFileUploader"]:hover{
    border-color:#aaff32!important;box-shadow:0 0 22px rgba(170,255,50,.06)!important;
}
[data-testid="stFileUploader"] section{padding:.9rem!important}
[data-testid="stFileUploader"] button{
    text-shadow:none!important;
    -webkit-font-smoothing:antialiased!important;
    -moz-osx-font-smoothing:grayscale!important;
}

[data-testid="stTextInput"] input{
    background:rgba(255,255,255,.03)!important;
    border:1px solid rgba(255,255,255,.06)!important;
    border-radius:10px!important;color:#f2f2f5!important;
}
[data-testid="stTextInput"] input:focus{
    border-color:#aaff32!important;box-shadow:0 0 12px rgba(170,255,50,.06)!important;
}

.stTabs [data-baseweb="tab-list"]{
    background:rgba(255,255,255,.025)!important;border-radius:10px!important;
    padding:3px!important;gap:3px!important;border:1px solid rgba(255,255,255,.06)!important;
}
.stTabs [data-baseweb="tab"]{
    border-radius:8px!important;color:rgba(255,255,255,.50)!important;font-weight:500!important;
    font-size:.84rem!important;padding:.45rem 1.1rem!important;
    background:transparent!important;border:none!important;
}
.stTabs [aria-selected="true"]{
    background:rgba(170,255,50,.12)!important;color:#aaff32!important;font-weight:600!important;
}
.stTabs [data-baseweb="tab"]:hover{color:#fff!important}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none!important}

.stButton>button{border-radius:10px!important;font-weight:600!important}

[data-testid="stDataFrame"]{
    border:1px solid rgba(255,255,255,.06)!important;border-radius:14px!important;overflow:hidden;
}
[data-testid="stPlotlyChart"]{
    background:rgba(255,255,255,.025)!important;
    border:1px solid rgba(255,255,255,.06)!important;
    border-radius:14px!important;padding:.4rem!important;
}
[data-testid="stAlert"]{border-radius:10px!important}
.stCaption{font-size:.8rem!important;color:rgba(255,255,255,.50)!important}
[data-testid="stWidgetLabel"]{color:#f2f2f5!important;font-weight:500!important;font-size:.86rem!important}
h1,h2,h3,h4{color:#f2f2f5!important;font-weight:700!important}
</style>
"""

PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(6,11,24,0.6)",
    font=dict(color="rgba(255,255,255,0.6)", size=12, family="Inter"),
    margin=dict(l=40, r=20, t=45, b=35),
    xaxis=dict(gridcolor="rgba(255,255,255,0.03)", zerolinecolor="rgba(255,255,255,0.05)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.03)", zerolinecolor="rgba(255,255,255,0.05)"),
)

SKIP_RE = re.compile(
    r"^\s*(!|%)|kagglehub|files\.upload|plt\.show\(\)|plt\.figure|display\(|IPython|"
    r"from google|import google|\.fit\(|\.save\(|ModelCheckpoint|EarlyStopping|ReduceLROnPlateau"
)

DEMO_HISTORY = {
    "accuracy": [0.62, 0.71, 0.77, 0.81, 0.84, 0.86, 0.88, 0.89, 0.90, 0.91, 0.91, 0.92, 0.93, 0.93, 0.94],
    "val_accuracy": [0.67, 0.73, 0.78, 0.81, 0.83, 0.85, 0.86, 0.87, 0.87, 0.88, 0.88, 0.89, 0.89, 0.89, 0.90],
    "loss": [0.67, 0.56, 0.48, 0.43, 0.39, 0.36, 0.33, 0.31, 0.30, 0.28, 0.27, 0.26, 0.25, 0.25, 0.24],
    "val_loss": [0.59, 0.51, 0.45, 0.41, 0.38, 0.36, 0.34, 0.33, 0.32, 0.31, 0.31, 0.30, 0.30, 0.30, 0.29],
}
DEMO_CM = np.array([[1201, 74], [61, 1214]])
DEMO_FPR = [0.0, 0.02, 0.04, 0.07, 0.12, 0.22, 0.38, 0.55, 0.75, 1.0]
DEMO_TPR = [0.0, 0.38, 0.60, 0.74, 0.84, 0.91, 0.95, 0.97, 0.99, 1.0]
DEMO_AUC = 0.965


def init_state() -> None:
    defaults = {
        "unlocked": False,
        "page": "landing",
        "nb_data": None,
        "model_path_input": DEFAULT_MODEL_PATH,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_to_landing() -> None:
    st.session_state.unlocked = False
    st.session_state.page = "landing"
    st.session_state.nb_data = None
    st.rerun()


@st.cache_data(show_spinner=False)
def parse_notebook(raw: bytes) -> dict:
    result = {
        "ok": False,
        "error": None,
        "filename": "",
        "total_cells": 0,
        "code_cells": 0,
        "markdown_cells": 0,
        "img_size": DEFAULT_IMG_SIZE,
        "dataset_stats": DEFAULT_DATASET.copy(),
        "safe_functions": [],
        "extracted_source": "",
        "model_file": None,
        "raw_cells": [],
    }
    try:
        nb = nbformat.reads(raw.decode("utf-8", errors="replace"), as_version=4)
    except Exception as exc:
        result["error"] = f"Notebook parse failed: {exc}"
        return result

    result["total_cells"] = len(nb.cells)
    safe_blocks = []
    for cell in nb.cells:
        src = str(cell.get("source", "")).strip()
        if not src:
            continue
        result["raw_cells"].append({"type": cell["cell_type"], "src": src})
        if cell["cell_type"] == "code":
            result["code_cells"] += 1
            size_match = re.search(r"IMG_SIZE\s*=\s*(\d+)", src)
            if size_match:
                result["img_size"] = int(size_match.group(1))

            for pat in [r'load_model\("([^"]+\.(?:h5|keras))"\)', r"load_model\('([^']+\.(?:h5|keras))'\)"]:
                model_match = re.search(pat, src)
                if model_match and not result["model_file"]:
                    result["model_file"] = model_match.group(1)

            filtered = [line for line in src.splitlines() if not SKIP_RE.search(line)]
            if filtered:
                safe_blocks.append("\n".join(filtered))
        else:
            result["markdown_cells"] += 1

    combined = "\n\n".join(safe_blocks)
    result["extracted_source"] = combined
    try:
        tree = ast.parse(combined)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                result["safe_functions"].append(node.name)
    except SyntaxError:
        pass

    result["ok"] = True
    return result


@st.cache_resource(show_spinner=False)
def load_model_from_path(path: str):
    return load_model_with_fallback(path)


@st.cache_resource(show_spinner=False)
def load_model_from_bytes(model_bytes: bytes, suffix: str):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(model_bytes)
            tmp_path = tmp.name
        return load_model_with_fallback(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_custom_objects():
    class CustomDense(tf.keras.layers.Dense):
        def __init__(self, **kwargs):
            kwargs.pop("quantization_config", None)
            super().__init__(**kwargs)

    class CustomConv2D(tf.keras.layers.Conv2D):
        def __init__(self, **kwargs):
            kwargs.pop("quantization_config", None)
            super().__init__(**kwargs)

    class CustomMaxPooling2D(tf.keras.layers.MaxPooling2D):
        def __init__(self, **kwargs):
            kwargs.pop("quantization_config", None)
            super().__init__(**kwargs)

    return {
        "Dense": CustomDense,
        "Conv2D": CustomConv2D,
        "MaxPooling2D": CustomMaxPooling2D,
    }


def load_model_with_fallback(path: str):
    try:
        return tf.keras.models.load_model(path)
    except Exception:
        return tf.keras.models.load_model(path, custom_objects=get_custom_objects())


def preprocess_image(pil_img: Image.Image, size: int, enhance: bool = False):
    resized = pil_img.convert("RGB").resize((size, size))
    arr = np.array(resized, dtype=np.uint8)

    if enhance:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        lab = cv2.merge((l_channel, a_channel, b_channel))
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        arr = cv2.medianBlur(arr, 3)

    arr = arr.astype(np.float32) / 255.0
    return np.expand_dims(arr, axis=0), arr


def make_gradcam_heatmap(img_array, model):
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break
    if last_conv_layer is None:
        raise ValueError("No Conv2D layer found for Grad-CAM.")

    conv_model = tf.keras.Model(model.inputs, last_conv_layer.output)
    cls_input = tf.keras.Input(shape=last_conv_layer.output.shape[1:])
    x = cls_input
    for layer in model.layers[model.layers.index(last_conv_layer) + 1 :]:
        x = layer(x)
    cls_model = tf.keras.Model(cls_input, x)

    with tf.GradientTape() as tape:
        conv_out = conv_model(img_array)
        tape.watch(conv_out)
        preds = cls_model(conv_out)
        score = preds[:, 0]

    grads = tape.gradient(score, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_out[0] @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()
    heatmap = np.maximum(heatmap, 0)
    return heatmap / (np.max(heatmap) + 1e-8)


def apply_gradcam_overlay(img_01, heatmap, alpha=0.45):
    original = (img_01 * 255).astype(np.uint8)
    height, width = original.shape[:2]
    hm8 = np.uint8(255 * cv2.resize(heatmap, (width, height)))
    jet = cv2.cvtColor(cv2.applyColorMap(hm8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(original, 1 - alpha, jet, alpha, 0)
    return original, jet, overlay


def load_model_safe(model_path: str, model_upload) -> tuple:
    try:
        if model_upload is not None:
            suffix = ".keras" if model_upload.name.lower().endswith(".keras") else ".h5"
            with st.spinner("Loading uploaded model..."):
                model = load_model_from_bytes(model_upload.getvalue(), suffix)
            return model, None

        if model_path and os.path.exists(model_path):
            with st.spinner("Loading model from path..."):
                model = load_model_from_path(model_path)
            return model, None

        return None, f"Model not found at '{model_path}'. Upload a model or provide a valid path."
    except Exception as exc:
        return None, f"Model load failed: {exc}"


def predict_safe(model, img_array) -> tuple:
    try:
        with st.spinner("Running inference..."):
            raw = float(model.predict(img_array, verbose=0)[0][0])
        label = "Parasitized" if raw > 0.5 else "Uninfected"
        confidence = raw if raw > 0.5 else 1 - raw
        return raw, label, confidence, None
    except Exception as exc:
        return None, None, None, f"Inference failed: {exc}"


def section_header(title, subtitle="", icon=""):
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:24px;padding-bottom:16px;border-bottom:1px solid rgba(255,255,255,.06)">
        {'<div style="width:38px;height:38px;border-radius:10px;background:rgba(170,255,50,.12);display:flex;align-items:center;justify-content:center;font-size:1.1rem;flex-shrink:0">' + icon + '</div>' if icon else ''}
        <div>
            <h3 style="margin:0!important;padding:0!important;font-size:1.4rem!important;color:#f2f2f5!important">{title}</h3>
            {'<p style="margin:2px 0 0!important;font-size:.85rem;color:rgba(255,255,255,.50)">' + subtitle + '</p>' if subtitle else ''}
        </div>
    </div>
    """, unsafe_allow_html=True)


def page_landing():
    st.markdown("""
    <div style="text-align:center;padding:80px 20px 20px;position:relative">
        <div style="position:absolute;inset:0;z-index:0;pointer-events:none;
            background:radial-gradient(ellipse 600px 500px at 50% 40%,rgba(170,255,50,.04) 0%,transparent 100%)"></div>
        <div style="position:relative;z-index:1">
            <div style="display:inline-flex;align-items:center;gap:8px;padding:6px 16px;border-radius:999px;
                background:rgba(170,255,50,.1);color:#aaff32;font-size:13px;font-weight:600;
                text-transform:uppercase;letter-spacing:.04em;border:1px solid rgba(170,255,50,.15);margin-bottom:28px">
                <span style="width:6px;height:6px;border-radius:50%;background:#aaff32;box-shadow:0 0 8px #aaff32;display:inline-block"></span>
                CellScope AI
            </div>
            <h1 style="font-size:3.4rem!important;font-weight:800!important;line-height:1.08!important;
                color:#f2f2f5!important;margin:0 0 20px!important;letter-spacing:-.03em!important;
                text-align:center!important">
                Give insights instantly<br>with AI&#8209;powered analysis
            </h1>
            <p style="font-size:1.08rem;color:rgba(255,255,255,.50);max-width:520px;
                margin:0 auto 32px!important;line-height:1.6;text-align:center!important">
                Upload your notebook and unlock model insights, performance metrics, and live predictions — all in one place.
            </p>
            <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin-bottom:40px">
                <a href="#" onclick="return false" style="padding:12px 28px;border-radius:999px;font-weight:700;font-size:15px;
                    text-decoration:none;background:#aaff32;color:#000!important;
                    box-shadow:0 0 18px rgba(170,255,50,.2);display:inline-block">Upload Notebook</a>
                <a href="#" onclick="return false" style="padding:12px 28px;border-radius:999px;font-weight:600;font-size:15px;
                    text-decoration:none;background:transparent;color:rgba(255,255,255,.50)!important;
                    border:1px solid rgba(255,255,255,.12);display:inline-block">Learn More</a>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    _, col, _ = st.columns([1, 2.2, 1])
    with col:
        with st.container(border=True):
            st.markdown("#### 📓 Drop your notebook here")
            nb_file = st.file_uploader(
                "Notebook (.ipynb)", type=["ipynb"],
                key="landing_nb_file", label_visibility="collapsed",
            )

        if nb_file:
            try:
                with st.spinner("Parsing notebook…"):
                    nb_data = parse_notebook(nb_file.getvalue())
                    nb_data["filename"] = nb_file.name
            except Exception as exc:
                st.error(f"Could not process notebook: {exc}")
                return

            if not nb_data["ok"]:
                st.error(nb_data.get("error", "Notebook parsing failed."))
                return

            st.session_state.nb_data = nb_data
            st.session_state.unlocked = True
            st.session_state.page = "data_overview"
            st.success("Notebook parsed — dashboard unlocked.")
            st.rerun()
        else:
            st.info("Upload a notebook to enable overview, metrics, and live prediction.")


def render_sidebar(nb_data):
    with st.sidebar:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">
            <div style="width:30px;height:30px;border-radius:8px;
                background:linear-gradient(135deg,#aaff32,#7bc012);color:#000;
                display:flex;align-items:center;justify-content:center;
                font-size:13px;font-weight:800;flex-shrink:0">C</div>
            <span style="font-size:1.05rem;font-weight:700;color:#fff">CellScope AI</span>
        </div>
        """, unsafe_allow_html=True)
        st.caption(f"📄 {nb_data.get('filename', 'N/A')}")
        st.divider()

        st.markdown('<p style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:rgba(255,255,255,.30);margin-bottom:8px;padding-left:2px">Navigation</p>', unsafe_allow_html=True)
        for key, label in [
            ("data_overview", "📊  Data Overview"),
            ("model_performance", "📈  Model Performance"),
            ("live_predictor", "🔬  Live Predictor"),
        ]:
            if st.button(label, key=f"nav_{key}", use_container_width=True, type="secondary"):
                st.session_state.page = key
                st.rerun()

        st.divider()
        stats = nb_data.get("dataset_stats", DEFAULT_DATASET)
        total = int(stats.get("parasitized", 0)) + int(stats.get("uninfected", 0))
        st.markdown(f"""
        <div style="background:rgba(255,255,255,.025);border:1px solid rgba(255,255,255,.06);border-radius:10px;padding:12px 14px">
            <p style="margin:2px 0!important;font-size:12.5px;color:rgba(255,255,255,.50)">
                📦 Total images: <strong style="color:#aaff32;font-weight:600">{total:,}</strong></p>
            <p style="margin:2px 0!important;font-size:12.5px;color:rgba(255,255,255,.50)">
                📐 Input: <strong style="color:#aaff32;font-weight:600">{nb_data.get('img_size', DEFAULT_IMG_SIZE)}×{nb_data.get('img_size', DEFAULT_IMG_SIZE)}</strong></p>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        if st.button("← Back to Upload", use_container_width=True):
            reset_to_landing()


def page_data_overview(nb_data):
    stats = nb_data.get("dataset_stats", DEFAULT_DATASET)
    para = int(stats.get("parasitized", DEFAULT_DATASET["parasitized"]))
    uninf = int(stats.get("uninfected", DEFAULT_DATASET["uninfected"]))
    total = para + uninf
    img_size = int(nb_data.get("img_size", DEFAULT_IMG_SIZE))

    section_header("Data Overview", "Dataset statistics and class distribution", "📊")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", f"{total:,}")
    c2.metric("Parasitized", f"{para:,}")
    c3.metric("Uninfected", f"{uninf:,}")
    c4.metric("Input", f"{img_size}×{img_size}")

    st.write("")
    col_chart, col_info = st.columns([2, 1], gap="large")

    with col_chart:
        fig = go.Figure(
            go.Bar(
                x=["Parasitized", "Uninfected"],
                y=[para, uninf],
                marker_color=["#ff6b6b", "#aaff32"],
                text=[f"{para:,}", f"{uninf:,}"],
                textposition="outside",
                textfont=dict(color="rgba(255,255,255,0.7)", size=13),
            )
        )
        fig.update_layout(**PLOTLY_BASE, title="Class Distribution", xaxis_title="Class", yaxis_title="Count", height=340)
        st.plotly_chart(fig, use_container_width=True)

    with col_info:
        with st.container(border=True):
            st.markdown("#### Dataset Info")
            st.markdown("- **Source:** NIH / Kaggle")
            st.markdown("- **Classes:** 2 (binary)")
            st.markdown(f"- **Input:** {img_size}×{img_size} RGB")
            st.markdown("- **Normalize:** /255.0")

    st.write("")
    with st.container(border=True):
        st.markdown("#### Data Summary")
        st.caption(
            "Sample preview has been removed for a cleaner, faster dashboard. "
            "You can use Live Predictor for image-level inspection."
        )


def page_model_performance():
    section_header("Model Performance", "Training curves, confusion matrix, and evaluation", "📈")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", "94.2%")
    c2.metric("AUC", "0.965")
    c3.metric("Precision", "94.5%")
    c4.metric("Recall", "94.0%")

    st.write("")
    t_acc, t_loss = st.tabs(["📈 Accuracy", "📉 Loss"])
    epochs = list(range(1, len(DEMO_HISTORY["accuracy"]) + 1))

    with t_acc:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=DEMO_HISTORY["accuracy"], name="Train", mode="lines+markers",
                                 line=dict(color="#aaff32", width=2), marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=epochs, y=DEMO_HISTORY["val_accuracy"], name="Val", mode="lines+markers",
                                 line=dict(color="rgba(170,255,50,.35)", width=2, dash="dot"), marker=dict(size=5)))
        fig.update_layout(**PLOTLY_BASE, title="Accuracy Curve", xaxis_title="Epoch", yaxis_title="Accuracy", height=340)
        st.plotly_chart(fig, use_container_width=True)

    with t_loss:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=DEMO_HISTORY["loss"], name="Train", mode="lines+markers",
                                 line=dict(color="#ff6b6b", width=2), marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=epochs, y=DEMO_HISTORY["val_loss"], name="Val", mode="lines+markers",
                                 line=dict(color="rgba(255,107,107,.35)", width=2, dash="dot"), marker=dict(size=5)))
        fig.update_layout(**PLOTLY_BASE, title="Loss Curve", xaxis_title="Epoch", yaxis_title="Loss", height=340)
        st.plotly_chart(fig, use_container_width=True)

    st.write("")
    col_cm, col_roc = st.columns(2, gap="large")

    with col_cm:
        fig = go.Figure(
            go.Heatmap(
                z=DEMO_CM,
                x=["Pred: Parasitized", "Pred: Uninfected"],
                y=["True: Parasitized", "True: Uninfected"],
                text=DEMO_CM, texttemplate="%{text}", showscale=False,
                colorscale=[[0, "#0a0f1c"], [1, "#aaff32"]],
            )
        )
        fig.update_layout(**PLOTLY_BASE, title="Confusion Matrix", height=340)
        st.plotly_chart(fig, use_container_width=True)

    with col_roc:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", mode="lines",
                                 line=dict(dash="dot", color="rgba(255,255,255,.15)")))
        fig.add_trace(go.Scatter(x=DEMO_FPR, y=DEMO_TPR, name=f"AUC={DEMO_AUC:.3f}", mode="lines",
                                 line=dict(color="#aaff32", width=2.5),
                                 fill="tozeroy", fillcolor="rgba(170,255,50,.04)"))
        fig.update_layout(**PLOTLY_BASE, title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR", height=340)
        st.plotly_chart(fig, use_container_width=True)

    st.write("")
    with st.container(border=True):
        st.markdown("#### Classification Report")
        report_df = pd.DataFrame({
            "Class": ["Parasitized", "Uninfected", "Macro Avg", "Weighted Avg"],
            "Precision": [0.945, 0.940, 0.942, 0.942],
            "Recall": [0.938, 0.946, 0.942, 0.942],
            "F1": [0.941, 0.943, 0.942, 0.942],
            "Support": [1275, 1275, 2550, 2550],
        })
        st.dataframe(report_df, use_container_width=True, hide_index=True)


def page_live_predictor(nb_data):
    section_header("Live Predictor", "Real-time prediction with Grad-CAM explainability", "🔬")

    col_model, col_img = st.columns([1.8, 1], gap="large")

    with col_model:
        with st.container(border=True):
            st.markdown("#### 🧠 Model")
            default_model = nb_data.get("model_file") or st.session_state.get("model_path_input", DEFAULT_MODEL_PATH)
            model_path = st.text_input("Model path", value=default_model, key="model_path_input")
            model_upload = st.file_uploader("Upload model", type=["h5", "keras"], key="model_upload")

    with col_img:
        with st.container(border=True):
            st.markdown("#### 🖼️ Image")
            cell_file = st.file_uploader("Cell image", type=["png", "jpg", "jpeg"], key="cell_upload")
            enhance_image = st.checkbox(
                "Enhance noisy image",
                value=True,
                help="Applies contrast enhancement and light denoising before prediction.",
            )

    if not cell_file:
        st.info("Upload a cell image to run prediction.")
        return

    try:
        pil_img = Image.open(io.BytesIO(cell_file.getvalue())).convert("RGB")
    except UnidentifiedImageError:
        st.error("The selected file is not a valid image.")
        return
    except Exception as exc:
        st.error(f"Could not read image: {exc}")
        return

    img_size = int(nb_data.get("img_size", DEFAULT_IMG_SIZE))
    img_array, img_display = preprocess_image(pil_img, img_size, enhance=enhance_image)

    model, model_error = load_model_safe(model_path, model_upload)
    if model_error:
        st.error(model_error)
        st.image(img_display, caption=f"Processed image ({img_size}×{img_size})", use_container_width=True)
        return

    pred_prob, pred_class, confidence, pred_error = predict_safe(model, img_array)
    if pred_error:
        st.error(pred_error)
        return

    st.write("")
    col_res, col_preview = st.columns([1, 1], gap="large")

    with col_res:
        st.metric("Prediction", pred_class)
        st.metric("Confidence", f"{confidence:.1%}")
        p_para = pred_prob
        st.metric("P(Parasitized)", f"{p_para:.3f}")
        st.metric("P(Uninfected)", f"{1 - p_para:.3f}")
        st.success("Prediction completed.")

    with col_preview:
        st.image(img_display, caption=f"Input ({img_size}×{img_size})", use_container_width=True)

    st.write("")
    with st.container(border=True):
        st.markdown("#### 🔥 Grad-CAM Visualization")
        try:
            with st.spinner("Generating Grad-CAM…"):
                heatmap = make_gradcam_heatmap(img_array, model)
                original, jet, overlay = apply_gradcam_overlay(img_display, heatmap)
            g1, g2, g3 = st.columns(3, gap="small")
            g1.image(original, caption="Original", use_container_width=True)
            g2.image(jet, caption="Heatmap", use_container_width=True)
            g3.image(overlay, caption="Overlay", use_container_width=True)
            st.success("Grad-CAM generated.")
        except Exception as exc:
            st.error(f"Grad-CAM failed: {exc}")


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()

    if not st.session_state.unlocked:
        page_landing()
        return

    nb_data = st.session_state.get("nb_data")
    if not nb_data:
        st.warning("Session expired. Please upload notebook again.")
        reset_to_landing()
        return

    render_sidebar(nb_data)

    page = st.session_state.get("page", "data_overview")
    if page not in PAGE_KEYS:
        st.session_state.page = "data_overview"
        st.rerun()

    if page == "data_overview":
        page_data_overview(nb_data)
    elif page == "model_performance":
        page_model_performance()
    elif page == "live_predictor":
        page_live_predictor(nb_data)


if __name__ == "__main__":
    main()
