"""Streamlit inspection demo. Use --locked for shared deployments."""

import argparse
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_pipeline import default_root, sample_image
from src.models import load_model, predict

st.set_page_config(page_title="Solar inspection", page_icon="☀️", layout="wide")


@st.cache_resource(max_entries=2)
def cached_model(path, modified):
    return load_model(path)


def title(label):
    return label.replace("_", " ").title()


parser = argparse.ArgumentParser()
parser.add_argument(
    "--model-path", default=str(default_root() / "models/best_model.pt")
)
parser.add_argument("--locked", action="store_true")
args, _ = parser.parse_known_args()
st.caption("SOLAR  /  PANEL INSPECTION")
st.title("Solar panel defect classification")
st.write(
    "Inspect one panel at a time. Scores reflect the model’s predictions and may be unreliable on unfamiliar images."
)
st.sidebar.header("Model details")
path = Path(
    args.model_path
    if args.locked
    else st.sidebar.text_input("Checkpoint path", args.model_path)
)
try:
    net, meta = cached_model(str(path), path.stat().st_mtime_ns)
except FileNotFoundError:
    st.warning(
        "Checkpoint missing. Train a model first, then select best_model.pt or restart with --model-path."
    )
    st.stop()
except Exception:
    st.error(
        "Could not load this checkpoint. Select an intact model produced by this project."
    )
    st.stop()
st.sidebar.write(meta["config"]["model"])
st.sidebar.metric("Training epoch", meta["epoch"])
st.sidebar.caption("Research demo only. Confirm findings with a qualified inspector.")
infrared = meta["config"].get("dataset") == "RaptorMaps-IR"
if infrared:
    st.info(
        "Infrared model · Upload a grayscale thermal crop of one module, like the Raptor Maps examples. Ordinary photographs are outside this model’s training data."
    )
left, right = st.columns([1, 1], gap="large")
with left:
    mode = (
        "Upload"
        if infrared
        else st.radio("Image source", ["Upload", "Generated sample"], horizontal=True)
    )
    if mode == "Upload":
        file = st.file_uploader(
            "Choose a panel image", type=["jpg", "jpeg", "png", "webp"]
        )
        if file is None:
            if not infrared:
                st.info("Upload a photo or choose Generated sample to try the demo.")
            st.stop()
        try:
            with Image.open(file, formats=["JPEG", "PNG", "WEBP"]) as im:
                if im.width * im.height > 20000000:
                    raise ValueError()
                image = im.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Choose a readable JPEG, PNG or WebP image up to 20 megapixels.")
            st.stop()
    else:
        label = st.selectbox(
            "Simulated condition",
            ["clean", "crack", "hotspot", "dust", "electrical_damage"],
            format_func=title,
        )
        if st.button("New sample"):
            st.session_state.seed = st.session_state.get("seed", 119) + 1
        image = sample_image(label, st.session_state.get("seed", 119))
    st.image(image, width="stretch")
with right:
    result = predict(net, image, meta)
    if infrared:
        st.info("Predicted IR class · " + title(result["label"]))
    elif result["label"] == "clean":
        st.success("Panel Status: Clean")
    else:
        st.warning("Defect Detected: " + title(result["label"]))
    st.metric("Confidence", f"{result['confidence']:.1%}")
    st.subheader("Class probabilities")
    for name, score in result["probabilities"].items():
        st.progress(score, text=f"{title(name)} · {score:.2%}")
