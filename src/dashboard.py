import streamlit as st
import cv2
import numpy as np
import time
import torch
import os
import glob
import pandas as pd
from pathlib import Path
import sys

# Add project root to python path to allow importing from src
sys.path.append(str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from src.benchmark import calculate_metrics

# Configure basic page layout
st.set_page_config(page_title="Surgical Segmentation Dashboard", layout="wide")
st.title("Surgical Tool Segmentation - Real-Time Dashboard")
st.markdown("Comparing Model Inference to Ground Truth on RTX 5060")

# Initialize session state for real-time FPS history
if "history" not in st.session_state:
    st.session_state["history"] = []

@st.cache_resource
def load_models():
    # Caching the model to avoid reloading on every Streamlit interaction
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    yolo_model = YOLO("yolov8n-seg.pt")
    
    # Load Pretrained UNet from torch hub
    unet_model = torch.hub.load('milesial/Pytorch-UNet', 'unet_carvana', pretrained=True, scale=0.5, trust_repo=True)
    unet_model.to(device)
    unet_model.eval()
    
    return yolo_model, unet_model, device

yolo_model, unet_model, device = load_models()

# Setup Sidebar controls
st.sidebar.header("Controls")
run_inference = st.sidebar.checkbox("Start Video Feed", value=False)

with st.sidebar.expander("ℹ️ About Models & Metrics"):
    st.markdown("""
    **Model Objectives:**
    - **UNet:** A classic, robust medical imaging baseline. It is highly accurate but typically slower, designed for off-line precision.
    - **YOLOv8-Seg:** A state-of-the-art real-time segmentation model. Designed for speed and scalability, making it ideal for live surgical streams.
    
    **Metrics Explained:**
    - **mIoU (Intersection over Union):** Measures the overlap between the prediction and the ground truth. 1.0 is a perfect match.
    - **Dice (F1-Score):** Similar to IoU but gives twice the weight to the intersection, penalizing false positives/negatives more symmetrically.
    - **Precision:** Of all pixels the model *predicted* as surgical tools, how many actually were?
    - **Recall:** Of all the *actual* surgical tool pixels, how many did the model successfully find?
    - **FPS:** Frames Per Second (1000 / Latency). Higher is better for real-time streams.
    - **VRAM:** Peak GPU memory usage. Lower means the model is lighter and can run on cheaper hardware.
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 MLflow Tracking")
st.sidebar.markdown(
    "Benchmarks are automatically logged to MLflow. "
    "[Open MLflow UI](http://localhost:8000) (Ensure you run `mlflow ui` on port 8000 to view)."
)

# Setup Main UI Placeholders
col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Original Video Feed")
    img_placeholder = st.empty()
with col2:
    st.subheader("2. Ground Truth Mask")
    gt_placeholder = st.empty()

col3, col4 = st.columns(2)
with col3:
    st.subheader("3. YOLOv8 Prediction")
    yolo_placeholder = st.empty()
with col4:
    st.subheader("4. UNet Prediction")
    unet_placeholder = st.empty()

st.subheader("Live Performance Metrics")
col_iou, col_dice, col_fps, col_vram = st.columns(4)
iou_metric = col_iou.empty()
dice_metric = col_dice.empty()
fps_metric = col_fps.empty()
vram_metric = col_vram.empty()

col_chart1, col_chart2 = st.columns(2)
with col_chart1:
    st.subheader("mIoU Comparison")
    iou_chart_placeholder = st.empty()
with col_chart2:
    st.subheader("FPS Comparison")
    fps_chart_placeholder = st.empty()


if run_inference:
    # Resolve data_dir absolutely relative to the project root (parent of src/)
    data_dir = Path(__file__).resolve().parent.parent / "data"
    
    # Identify video subdirectories that contain images
    video_dirs = []
    if data_dir.exists():
        for p in data_dir.iterdir():
            if p.is_dir() and any(p.glob("*.*")): # If folder has any files
                video_dirs.append(p.name)
    video_dirs = sorted(video_dirs)
    
    if video_dirs:
        selected_video = st.sidebar.selectbox("Select Video Sequence", ["All Videos"] + video_dirs)
        if selected_video == "All Videos":
            image_paths = sorted([str(p) for p in data_dir.rglob('*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg'] and 'mask' not in p.name.lower()])
        else:
            image_paths = sorted([str(p) for p in (data_dir / selected_video).rglob('*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg'] and 'mask' not in p.name.lower()])
    else:
        image_paths = []

    # Check if dataset is present; if not, use dummy simulated feed
    has_data = len(image_paths) > 0
    st.sidebar.info(f"Dataset Images Found: {len(image_paths)}")
    if not has_data:
        st.sidebar.warning("No dataset found in data/. Running dummy simulated stream.")
        image_paths = ["dummy"]
    
    # Create an iterator loop to push frames continuously
    frame_idx = 0
    while run_inference:
        start_time = time.time()
        
        # 1. Fetch image and mask
        if has_data:
            if frame_idx >= len(image_paths):
                # Loop video
                frame_idx = 0
                
            img_path = image_paths[frame_idx]
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (640, 480))
            else:
                img = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Attempt to find mask
            # Try original CholecSeg8k pattern
            mask_path = img_path.replace('_endo.png', '_endo_mask.png')
            if not os.path.exists(mask_path):
                # Try generic pattern (e.g. img_name_mask.png)
                base_name = Path(img_path).stem
                mask_path = str(Path(img_path).parent / f"{base_name}_mask.png")
                
            if os.path.exists(mask_path):
                gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if gt_mask is not None:
                    gt_mask = cv2.resize(gt_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    gt_mask = (gt_mask > 0).astype(np.uint8)
                else:
                    gt_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
            else:
                gt_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
                
            frame_idx += 1
        else:
            # Dummy RGB noise to simulate a camera feed load
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            gt_mask = np.zeros((480, 640), dtype=np.uint8)
            
        # 2. Run YOLO Inference
        yolo_start = time.time()
        yolo_results = yolo_model(img, device=device, verbose=False)
        yolo_latency = time.time() - yolo_start
        yolo_fps = 1.0 / (yolo_latency + 1e-6)
        
        yolo_pred_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        if yolo_results[0].masks is not None:
            masks_data = yolo_results[0].masks.data.cpu().numpy()
            if len(masks_data) > 0:
                combined_mask = np.any(masks_data > 0.5, axis=0).astype(np.uint8)
                yolo_pred_mask = cv2.resize(combined_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                
        # 3. Run UNet Inference
        unet_start = time.time()
        input_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        input_tensor = input_tensor.to(device)
        with torch.no_grad():
            unet_out = unet_model(input_tensor)
            # The model outputs raw logits, apply sigmoid to get probability
            unet_prob = torch.sigmoid(unet_out).squeeze().cpu().numpy()
        unet_latency = time.time() - unet_start
        unet_fps = 1.0 / (unet_latency + 1e-6)
        
        # UNet Carvana model might output a multi-channel or single channel mask. 
        if unet_prob.ndim == 3: # multi-class
            unet_pred_mask = np.argmax(unet_prob, axis=0).astype(np.uint8)
        else:
            unet_pred_mask = (unet_prob > 0.5).astype(np.uint8)
        unet_pred_mask = cv2.resize(unet_pred_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        # 4. Calculate metrics
        y_iou, y_dice, _, _ = calculate_metrics(yolo_pred_mask, gt_mask)
        u_iou, u_dice, _, _ = calculate_metrics(unet_pred_mask, gt_mask)
        
        vram_usage = torch.cuda.max_memory_allocated(device=device) / (1024 ** 2) if device != "cpu" else 0.0
        
        st.session_state["history"].append({
            "YOLO_FPS": yolo_fps,
            "UNet_FPS": unet_fps,
            "YOLO_mIoU": y_iou,
            "UNet_mIoU": u_iou
        })
        if len(st.session_state["history"]) > 60:
            st.session_state["history"].pop(0)
            
        # 5. Push Updates to UI Placeholders
        img_placeholder.image(img, channels="RGB")
        gt_placeholder.image(gt_mask * 255, clamp=True)
        yolo_placeholder.image(yolo_pred_mask * 255, clamp=True)
        unet_placeholder.image(unet_pred_mask * 255, clamp=True)
        
        iou_metric.metric("mIoU (YOLO | UNet)", f"{y_iou:.3f} | {u_iou:.3f}")
        dice_metric.metric("Dice (YOLO | UNet)", f"{y_dice:.3f} | {u_dice:.3f}")
        fps_metric.metric("FPS (YOLO | UNet)", f"{yolo_fps:.1f} | {unet_fps:.1f}")
        vram_metric.metric("Total Peak VRAM", f"{vram_usage:.1f} MB")
        
        hist_df = pd.DataFrame(st.session_state["history"])
        iou_chart_placeholder.line_chart(hist_df[["YOLO_mIoU", "UNet_mIoU"]], height=200)
        fps_chart_placeholder.line_chart(hist_df[["YOLO_FPS", "UNet_FPS"]], height=200)
        
        # Limit UI refresh rate
        time.sleep(0.033)
