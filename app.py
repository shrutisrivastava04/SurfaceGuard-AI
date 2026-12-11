import numpy as np
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from models import EfficientNetB2UNet, ScratchUNet, SegFormerB3MultiLabel

REPO_ID = "shrutisrivastava/surfaceguard-weights"  
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = [(230, 57, 70), (33, 158, 188), (255, 183, 3), (131, 56, 236)]
MODELS = {
    "SegFormer-B3 (final)": (SegFormerB3MultiLabel, "segformer.pth", [.2, .2, .45, .45], [0, 0, .5, 0], [50, 25, 25, 50]),
    "EfficientNet-B2 U-Net": (EfficientNetB2UNet, "effnet.pth", [.15, .15, .4, .45], [0, 0, 0, .5], [0, 50, 100, 200]),
    "Scratch U-Net": (ScratchUNet, "scratch.pth", [.15, .15, .15, .25], [0, 0, 0, 0], [0, 100, 50, 200]),
}


@st.cache_resource(max_entries=1, show_spinner="Loading model...")
def load_model(name):
    cls, filename = MODELS[name][:2]
    path = hf_hub_download(REPO_ID, filename, token=st.secrets.get("HF_TOKEN"))
    model = cls()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def predict(model, image):
    x = np.asarray(image.resize((800, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None]
    total = 0
    flips = [[], [3], [2], [2, 3]]  # same test-time augmentation as training notebook
    with torch.inference_mode():
        for dims in flips:
            p = torch.sigmoid(model(torch.flip(x, dims)))
            total = total + torch.flip(p, dims)
    return (total / len(flips))[0].numpy()


def rle_encode(mask):
    padded = np.concatenate(([0], mask.reshape(-1, order="F"), [0]))
    changes = np.where(padded[1:] != padded[:-1])[0] + 1
    return " ".join(f"{s} {e - s}" for s, e in zip(changes[::2], changes[1::2]))


st.set_page_config(page_title="SurfaceGuard AI", layout="wide")
st.title("SurfaceGuard AI")
st.write("Upload a surface image to find and outline defects.")

name = st.sidebar.selectbox("Model", list(MODELS))
opacity = st.sidebar.slider("Mask opacity", 0.1, 0.9, 0.5)
file = st.file_uploader("Surface image (800 x 128 works best)", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    with st.spinner("Inspecting..."):
        probs = predict(load_model(name), image)
    _, _, thresholds, tops, areas = MODELS[name]
    overlay = np.asarray(image.resize((800, 128)), dtype=np.float32).copy()
    rows = []
    for i, defect in enumerate(DEFECTS):
        mask = (probs[i] >= thresholds[i]).astype(np.uint8)
        if probs[i].max() < tops[i] or mask.sum() < areas[i]:
            mask[:] = 0
        overlay[mask == 1] = (1 - opacity) * overlay[mask == 1] + opacity * np.array(COLORS[i])
        rows.append({"defect": defect, "max_prob": round(float(probs[i].max()), 3), "found": bool(mask.any()), "pixels": int(mask.sum()), "mask_rle": rle_encode(mask)})

    st.image(image, caption="Original", width="stretch")
    st.image(overlay.astype(np.uint8), caption="Detected defects", width="stretch")
    legend = "".join(f"<span style='color:rgb{c};margin-right:1.5em'>■ {d}</span>" for d, c in zip(DEFECTS, COLORS))
    st.markdown(legend, unsafe_allow_html=True)
    found = [r["defect"] for r in rows if r["found"]]
    if found:
        st.error("Defects found: " + ", ".join(found))
    else:
        st.success("No defects found.")
    st.dataframe(rows, hide_index=True)
