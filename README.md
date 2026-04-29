# Surgical Motion Segmentation Benchmark

A GPU-accelerated benchmarking and real-time visualization pipeline for surgical tool segmentation. This project compares traditional medical imaging baselines (UNet) against state-of-the-art real-time architectures (YOLOv8-Seg) to determine the best approach for live surgical streams.

---

## 🎯 Model Objectives

The primary goal of this project is to evaluate and deploy segmentation models capable of parsing surgical footage in real time. We compare two distinct architectural paradigms:

### 1. UNet (The Classic Baseline)
- **Objective**: Establish a baseline for accuracy.
- **Characteristics**: UNet is the gold standard for medical image segmentation. It features a symmetric encoder-decoder structure with skip connections, preserving spatial precision.
- **Trade-offs**: While highly accurate, its large computational footprint often makes it too slow for real-time inference (>30 FPS) without significant optimization (like TensorRT).

### 2. YOLOv8-Seg (The Real-Time Challenger)
- **Objective**: Achieve high-speed segmentation suitable for live video feeds.
- **Characteristics**: YOLOv8 extends the famous "You Only Look Once" object detection paradigm into instance segmentation. It sacrifices minor pixel-perfect accuracy for massive gains in speed.
- **Trade-offs**: Extremely fast and scalable, but struggles slightly with tiny, highly intricate object boundaries compared to UNet.

---

## 🏗️ Architecture & Scalability

The system is designed for **portability, scalability, and high performance**:

- **FastAPI**: Serves as the primary web application framework, providing health checks and exposing potential API endpoints for future inference-as-a-service.
- **Streamlit**: Provides a reactive, browser-based UI for visualizing the video feed alongside model predictions. It enables live frame-rate (FPS) monitoring and interactive exploration.
- **Docker + NVIDIA Container Toolkit**: The entire environment is containerized. It automatically leverages host GPU resources via the `--gpus all` flag, ensuring seamless setup across Linux and Windows (WSL2) environments without CUDA version hell.
- **MLflow**: Tracks experiment parameters, metrics (mIoU, Dice, Latency), and artifacts (detailed CSVs). This allows systematic comparison as models are retrained or hyper-parameters change.

---

## 📂 Codebase Structure & Function Directory

### `src/benchmark.py`
The core script for running standardized evaluations across models.
- **`CholecSeg8kDataset`**: A PyTorch Dataset wrapper that recursively crawls the dataset directory to flexibly discover images and masks.
- **`calculate_metrics()`**: Computes detailed segmentation metrics per frame, including mIoU, Dice (F1-Score), Precision, and Recall.
- **`benchmark_unet()`**: Loads a PyTorch Hub UNet, runs inference, tracks per-frame Latency/VRAM/Metrics, and aggregates results.
- **`benchmark_yolov8()`**: Loads YOLOv8, extracts segmentation masks, computes identical metrics for 1:1 comparison.
- **`main()`**: Initializes MLflow, runs benchmarks sequentially, saves detailed CSV artifacts, and logs global metrics.

### `src/dashboard.py`
The Streamlit application providing real-time visual feedback.
- **Dual-Model Execution**: Runs YOLOv8 and UNet side-by-side dynamically.
- **Sidebar UI**: Allows selecting specific video sequences from the dataset or running through all sequences. Features a collapsible explanation of the metrics and an MLflow link.
- **Comparative Metrics**: Renders real-time line charts tracking mIoU and FPS of both models simultaneously.
- **Throttling Logic (`time.sleep(0.033)`)**: Artificially limits the loop to 30 FPS. This prevents the GPU from processing frames faster than the Streamlit frontend and browser cache can handle, preventing memory exhaustion errors.

### `src/main.py`
The FastAPI application entry point.
- **`@app.get("/")`**: A simple health check confirming the server is alive and reporting the active CUDA device.

### `Dockerfile`
- Uses `nvidia/cuda:12.1.1-runtime-ubuntu22.04` as the base image.
- Installs Python 3.10 and necessary system libraries (`libgl1`, `libglib2.0-0` for OpenCV).
- Installs Python dependencies (`requirements.txt`) and exposes ports 8000 (FastAPI) and 8501 (Streamlit).

---

## 🚀 Setup & Run Instructions

### 1. Data Preparation
Extract the CholecSeg8k dataset (or any custom folders) into the `data/` directory at the project root. The dashboard and benchmark scripts flexibly search for any `.png`, `.jpg`, or `.jpeg` files.
To pair a mask, the script looks for `_mask` in the filename, or assumes no mask is provided. Ensure your dataset is inside a subfolder (e.g. `data/video_01/`).

### 2. Build the Docker Image
```bash
docker build -t surgical_segmentation_app .
```

### 3. Run the Container
Run the container, attaching your GPU and mapping the necessary ports:
```bash
docker run --gpus all -p 8000:8000 -p 8501:8501 -v ${PWD}:/app -it surgical_segmentation_app /bin/bash
```

### 4. Execute Benchmarks
Inside the container, run the benchmark script to generate MLflow tracking data and detailed CSVs:
```bash
python src/benchmark.py
```

### 5. Launch the Dashboard
Inside the container, start the Streamlit UI on port 8000 (if you only exposed port 8000 via Docker):
```bash
python -m streamlit run src/dashboard.py --server.port=8000 --server.address=0.0.0.0
```
Then, access `http://localhost:8000` in your host machine's browser.

### 6. View MLflow Tracking
Benchmarks automatically log hyperparameters and scores to MLflow under the `mlruns/` directory.
To view the UI, stop the dashboard (`CTRL+C`) and run:
```bash
mlflow ui --host 0.0.0.0 --port 8000
```
Then visit `http://localhost:8000` to compare the `UNet` and `YOLOv8` runs side-by-side.
