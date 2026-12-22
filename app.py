"""Pedestrian segmentation demo (U-Net, Penn-Fudan) - Streamlit app."""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).parent
SIZE = 128

st.set_page_config(page_title="Pedestrian Segmentation with U-Net", layout="wide")


@st.cache_resource
def load_model():
    interpreter = Interpreter(model_path=str(ROOT / "model.tflite"))
    interpreter.allocate_tensors()
    return interpreter


@st.cache_data(max_entries=20)
def predict(rgb):
    """rgb: (128, 128, 3) uint8 array -> (128, 128) foreground probabilities."""
    x = rgb.astype(np.float32)[None] / 255.0
    interpreter = load_model()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], x)
    interpreter.invoke()
    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0, ..., 0].copy()


def dice_iou(y_true, y_pred, eps=1e-7):
    inter = np.sum(y_true & y_pred)
    total = np.sum(y_true) + np.sum(y_pred)
    union = np.sum(y_true | y_pred)
    return (2 * inter + eps) / (total + eps), (inter + eps) / (union + eps)


def mask_image(mask, size):
    return Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)


def overlay_image(image, mask):
    arr = np.asarray(image).astype(np.float32)
    m = np.asarray(mask_image(mask, image.size)) > 0
    arr[m] = 0.5 * arr[m] + 0.5 * np.array([255, 40, 40])
    return Image.fromarray(arr.astype(np.uint8))


st.title("Pedestrian Segmentation with U-Net")
st.write("The model labels every pixel of a street image as pedestrian or background. "
         "Pick a sample test image or upload your own.")

metrics_file = ROOT / "metrics.json"
if metrics_file.exists():
    m = json.loads(metrics_file.read_text())
    cols = st.columns(3)
    cols[0].metric("Test Dice (mean per image)", f"{m['dice']:.3f}")
    cols[1].metric("Test IoU (mean per image)", f"{m['iou']:.3f}")
    cols[2].metric("Test pixel accuracy", f"{m['pixel_accuracy']:.3f}")

source = st.radio("Image source", ["Sample test images", "Upload an image"], horizontal=True)
threshold = st.slider("Prediction threshold", 0.05, 0.95, 0.50, 0.05)

image, truth = None, None
if source == "Sample test images":
    samples = sorted((ROOT / "samples").glob("*_image.png"))
    names = [p.name.replace("_image.png", "") for p in samples]
    name = st.selectbox("Sample", names)
    if name:
        image = Image.open(ROOT / "samples" / f"{name}_image.png").convert("RGB")
        truth = np.asarray(Image.open(ROOT / "samples" / f"{name}_mask.png").convert("L")) > 127
else:
    upload = st.file_uploader("Street image (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if upload:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
        image.thumbnail((1200, 1200))

if image is not None:
    small = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR))
    pred = predict(small) >= threshold

    panels = [("Original image", image)]
    if truth is not None:
        panels.append(("Ground-truth mask", mask_image(truth, image.size)))
    panels += [("Predicted mask", mask_image(pred, image.size)),
               ("Overlay", overlay_image(image, pred))]
    for col, (title, picture) in zip(st.columns(len(panels)), panels):
        col.image(picture, caption=title, width="stretch")

    if truth is not None:
        d, i = dice_iou(truth, pred)
        st.write(f"**Dice:** {d:.3f}  |  **IoU:** {i:.3f}")
    st.write(f"Pixels predicted as pedestrian: {pred.mean():.1%}")
    if not pred.any():
        st.info("No pedestrian pixels were found at this threshold. Try lowering it.")
