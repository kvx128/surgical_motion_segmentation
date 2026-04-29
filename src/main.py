from fastapi import FastAPI
import torch
import cv2
import mlflow
from ultralytics import YOLO

app = FastAPI(
    title="Surgical Tool Segmentation Benchmarker",
    description="API for benchmarking surgical tool segmentation models.",
    version="0.1.0",
)

@app.on_event("startup")
async def startup_event():
    # Setup MLflow or initialize models here
    pass

@app.get("/")
def read_root():
    return {
        "status": "online",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}
