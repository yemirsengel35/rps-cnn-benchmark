import threading
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from ai_edge_litert.interpreter import Interpreter, OpResolverType

st.set_page_config(
    page_title="Lab 3 — Pretrained CNN Transfer Learning Benchmark",
    page_icon="✊",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "assets" / "plots"
TABLES_DIR = BASE_DIR / "assets" / "tables"
EXAMPLES_DIR = BASE_DIR / "assets" / "examples"
CACHE_DIR = Path("/tmp/rps_litert_models")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["rock", "paper", "scissors"]
MODEL_ORDER = ["ResNet50", "VGG16", "MobileNetV2", "EfficientNetB0"]
IMG_SIZE = 224

def preprocess_np(img_pil, model_name):
    img_resized = img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
    if model_name in ("VGG16", "ResNet50"):
        x = x[..., ::-1].copy()  # RGB -> BGR (contiguous)
        x[..., 0] -= 103.939
        x[..., 1] -= 116.779
        x[..., 2] -= 123.68
    elif model_name == "MobileNetV2":
        x = (x / 127.5) - 1.0
    elif model_name == "EfficientNetB0":
        pass
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return np.ascontiguousarray(x, dtype=np.float32)

def resolve_model_path(model_name):
    single_file = MODELS_DIR / f"{model_name}.tflite"
    if single_file.exists():
        return single_file

    assembled = CACHE_DIR / f"{model_name}.tflite"
    if not assembled.exists():
        parts = sorted(MODELS_DIR.glob(f"{model_name}.tflite.part*"))
        if not parts:
            raise FileNotFoundError(f"Model files missing for {model_name}")
        with open(assembled, "wb") as out_f:
            for part in parts:
                out_f.write(part.read_bytes())
    return assembled

@st.cache_resource(show_spinner=False)
def get_interpreter(model_name):
    model_path = resolve_model_path(model_name)
    interp = Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    inp_det = interp.get_input_details()[0]
    if list(inp_det["shape"]) != [1, IMG_SIZE, IMG_SIZE, 3]:
        interp.resize_tensor_input(inp_det["index"], [1, IMG_SIZE, IMG_SIZE, 3])
    interp.allocate_tensors()
    return interp, threading.Lock()

def run_inference(img_pil, model_name):
    interp, lock = get_interpreter(model_name)
    x = preprocess_np(img_pil, model_name)
    inp_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]

    with lock:
        t0 = time.perf_counter()
        interp.set_tensor(inp_idx, x)
        interp.invoke()
        probs = np.array(interp.get_tensor(out_idx)[0], dtype=np.float32).copy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return probs, elapsed_ms

@st.cache_data
def load_csv(filename):
    p = TABLES_DIR / filename
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

st.title("✊✋✌️ Comparative Evaluation of Four Pretrained CNN Architectures")
st.caption(
    "Transfer Learning & Fine-Tuning Benchmark on the Official Rock-Paper-Scissors Dataset "
    "(224×224 RGB | 372 Untouched Official Test Images | Seed 42)"
)

tab_demo, tab_tables, tab_plots = st.tabs([
    "Live Classification Demo",
    "Comparative Tables & Results",
    "Plots & Confusion Matrices",
])

with tab_demo:
    col_left, col_right = st.columns([1, 1.3], gap="large")

    with col_left:
        source_mode = st.radio(
            "Image Source",
            ["Select Unseen Official Test Image", "Upload Your Own Image"],
            horizontal=True,
        )

        selected_img = None
        selected_caption = ""

        if source_mode == "Select Unseen Official Test Image":
            example_paths = sorted(EXAMPLES_DIR.glob("*.png"))
            if example_paths:
                labels = [p.stem.replace("_", " ").title() for p in example_paths]
                choice_idx = st.selectbox(
                    "Choose an unseen test image",
                    range(len(example_paths)),
                    format_func=lambda i: labels[i],
                )
                chosen_path = example_paths[choice_idx]
                selected_img = Image.open(chosen_path).convert("RGB")
                selected_caption = f"Unseen Test Sample: {chosen_path.name}"
        else:
            uploaded = st.file_uploader(
                "Upload a hand gesture photo (PNG / JPG / WEBP)",
                type=["png", "jpg", "jpeg", "webp"],
            )
            if uploaded is not None:
                selected_img = Image.open(uploaded).convert("RGB")
                selected_caption = f"Uploaded Image: {uploaded.name}"

        model_choice = st.selectbox(
            "Architecture Mode",
            ["Compare All 4 Models", "ResNet50", "VGG16", "MobileNetV2", "EfficientNetB0"],
        )

        if selected_img is not None:
            st.image(selected_img, caption=selected_caption, width=320)

    with col_right:
        if selected_img is None:
            st.info("Upload an image or select one of the unseen test images on the left to run inference.")
        else:
            targets = MODEL_ORDER if model_choice == "Compare All 4 Models" else [model_choice]
            rows = []
            primary_probs = None
            primary_name = targets[0]

            with st.spinner("Running LiteRT inference..."):
                for m_name in targets:
                    probs, ms = run_inference(selected_img, m_name)
                    if not np.isfinite(probs).all():
                        rows.append({
                            "Architecture": m_name,
                            "Predicted Class": "NaN ERROR",
                            "Confidence (%)": None,
                            "Rock (%)": None,
                            "Paper (%)": None,
                            "Scissors (%)": None,
                            "CPU Latency (ms)": round(ms, 1),
                        })
                        continue

                    pred_idx = int(np.argmax(probs))
                    if primary_probs is None:
                        primary_probs = probs
                    rows.append({
                        "Architecture": m_name,
                        "Predicted Class": CLASS_NAMES[pred_idx].upper(),
                        "Confidence (%)": round(float(probs[pred_idx]) * 100.0, 2),
                        "Rock (%)": round(float(probs[0]) * 100.0, 2),
                        "Paper (%)": round(float(probs[1]) * 100.0, 2),
                        "Scissors (%)": round(float(probs[2]) * 100.0, 2),
                        "CPU Latency (ms)": round(ms, 1),
                    })

            if primary_probs is None:
                st.error("Model output returned NaN even without XNNPACK — models need float32 re-export.")
            else:
                top_idx = int(np.argmax(primary_probs))
                st.success(
                    f"**{primary_name}** predicted **{CLASS_NAMES[top_idx].upper()}** "
                    f"with **{primary_probs[top_idx] * 100:.2f}%** confidence."
                )
                st.subheader(f"Class Probabilities ({primary_name})")
                prob_df = pd.DataFrame({
                    "Class": [c.title() for c in CLASS_NAMES],
                    "Probability": [float(p) for p in primary_probs],
                }).set_index("Class")
                st.bar_chart(prob_df)

            st.subheader("Side-by-Side Prediction Details")
            st.dataframe(pd.DataFrame(rows), hide_index=True)

with tab_tables:
    st.subheader("Section 9 — Comparative Results Summary")
    st.dataframe(load_csv("comparative_results_table.csv"), hide_index=True)

    st.subheader("Feature Extraction vs. Fine-Tuning Test Comparison")
    st.dataframe(load_csv("fe_vs_ft_comparison.csv"), hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Table 1 — Dataset Details & Class Counts")
        st.dataframe(load_csv("table1_dataset_details.csv"), hide_index=True)
    with c2:
        st.subheader("Table 3 — Final Official Test Metrics")
        st.dataframe(load_csv("table3_test_metrics.csv"), hide_index=True)

    st.subheader("Table 2 — Training Configuration & Parameter Counts")
    st.dataframe(load_csv("table2_training_config.csv"), hide_index=True)

    st.subheader("Table 4 — Computational Comparison")
    st.dataframe(load_csv("table4_computational_comparison.csv"), hide_index=True)

with tab_plots:
    plot_pairs = [
        ("figure1_accuracy_curves.png", "Figure 1: Training & Validation Accuracy Curves",
         "figure2_loss_curves.png", "Figure 2: Training & Validation Loss Curves"),
        ("figure3_test_acc_f1_comparison.png", "Figure 3: Test Accuracy & Macro F1 Comparison",
         "figure5_size_inference_comparison.png", "Figure 5: Model Size & Inference Speed Comparison"),
        ("figure4_confusion_matrices.png", "Figure 4: Confusion Matrices (372 Official Test Images)",
         "unseen_demo_predictions.png", "Unseen Test Image Demonstration (6 Samples)"),
    ]
    for left_f, left_cap, right_f, right_cap in plot_pairs:
        col1, col2 = st.columns(2)
        with col1:
            p1 = PLOTS_DIR / left_f
            if p1.exists():
                st.image(str(p1), caption=left_cap)
        with col2:
            p2 = PLOTS_DIR / right_f
            if p2.exists():
                st.image(str(p2), caption=right_cap)
