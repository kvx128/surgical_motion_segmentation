import os
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import mlflow
from ultralytics import YOLO

class CholecSeg8kDataset(torch.utils.data.Dataset):
    """
    Dataloader for CholecSeg8k dataset.
    Expects dataset structured generally with images and masks.
    """
    def __init__(self, data_dir, image_size=(640, 640)):
        self.data_dir = data_dir
        self.image_size = image_size
        
        # CholecSeg8k structure usually has frames inside video folders
        data_path = Path(data_dir)
        self.image_paths = sorted([str(p) for p in data_path.rglob('*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg'] and 'mask' not in p.name.lower()])
        
        # Determine masks dynamically
        self.mask_paths = []
        for img_path in self.image_paths:
            # Try original CholecSeg8k pattern
            mask_path = img_path.replace('_endo.png', '_endo_mask.png')
            if not os.path.exists(mask_path):
                # Try generic pattern (e.g. img_name_mask.png)
                base_name = Path(img_path).stem
                mask_path = str(Path(img_path).parent / f"{base_name}_mask.png")
            self.mask_paths.append(mask_path)
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            # Fallback for empty/missing data to allow script to run
            img = np.zeros((self.image_size[1], self.image_size[0], 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.image_size)
            
        # Load mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            # Fallback for empty/missing data
            mask = np.zeros((self.image_size[1], self.image_size[0]), dtype=np.uint8)
        else:
            mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
            # Normalize to binary (e.g. background=0, foreground/tools=1)
            # You may want to modify this for multi-class surgical tools
            mask = (mask > 0).astype(np.uint8) 
            
        return img, mask, img_path

def calculate_metrics(pred_mask, true_mask, num_classes=2):
    """Calculate mIoU, Dice, Precision, and Recall"""
    ious, dices, precisions, recalls = [], [], [], []
    for cls in range(num_classes):
        pred_inds = (pred_mask == cls)
        target_inds = (true_mask == cls)
        
        tp = (pred_inds & target_inds).sum()
        fp = (pred_inds & ~target_inds).sum()
        fn = (~pred_inds & target_inds).sum()
        
        union = tp + fp + fn
        
        # IoU
        ious.append(float(tp) / float(max(union, 1)) if union > 0 else float('nan'))
        
        # Dice (F1)
        dices.append(2 * float(tp) / max(2 * tp + fp + fn, 1) if (2*tp + fp + fn) > 0 else float('nan'))
        
        # Precision
        precisions.append(float(tp) / max(tp + fp, 1) if (tp + fp) > 0 else float('nan'))
        
        # Recall
        recalls.append(float(tp) / max(tp + fn, 1) if (tp + fn) > 0 else float('nan'))
        
    return np.nanmean(ious), np.nanmean(dices), np.nanmean(precisions), np.nanmean(recalls)

def benchmark_unet(model, dataset, device):
    """Benchmarks UNet latency, VRAM usage, and metrics per frame."""
    model.eval()
    frame_results = []
    
    if device.type != 'cpu':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device=device)
    
    with torch.no_grad():
        for i in range(len(dataset)):
            img, true_mask, img_path = dataset[i]
            
            # Preprocess for UNet (NCHW, normalized)
            input_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            input_tensor = input_tensor.to(device)
            
            torch.cuda.synchronize()
            start_time = time.time()
            
            outputs = model(input_tensor)
            
            torch.cuda.synchronize()
            latency = (time.time() - start_time) * 1000
            
            if device.type != 'cpu':
                vram_usage = torch.cuda.max_memory_allocated(device=device) / (1024 ** 2)
            else:
                vram_usage = 0.0
            
            # Postprocess output (UNet Carvana returns 2 channels; take argmax for class prediction)
            if isinstance(outputs, dict):
                outputs = outputs['out']
            preds = torch.argmax(outputs, dim=1)
            pred_mask = preds.squeeze().cpu().numpy().astype(np.uint8)
            
            # If shape mismatch (e.g., model output resolution differs), resize
            if pred_mask.shape != true_mask.shape:
                pred_mask = cv2.resize(pred_mask, (true_mask.shape[1], true_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
                
            iou, dice, precision, recall = calculate_metrics(pred_mask, true_mask)
            
            video_name = Path(img_path).parent.name if img_path != "dummy" else "dummy_video"
            frame_name = Path(img_path).name if img_path != "dummy" else f"dummy_frame_{i}"
            
            frame_results.append({
                "Video": video_name,
                "Frame": frame_name,
                "Latency_ms": latency,
                "VRAM_MB": vram_usage,
                "IoU": iou,
                "Dice": dice,
                "Precision": precision,
                "Recall": recall
            })
            
    df = pd.DataFrame(frame_results)
    avg_latency = df["Latency_ms"].mean() if not df.empty else 0.0
    avg_vram = df["VRAM_MB"].max() if not df.empty else 0.0
    avg_iou = df["IoU"].mean() if not df.empty else 0.0
    avg_dice = df["Dice"].mean() if not df.empty else 0.0
    avg_precision = df["Precision"].mean() if not df.empty else 0.0
    avg_recall = df["Recall"].mean() if not df.empty else 0.0
    
    return df, avg_iou, avg_dice, avg_precision, avg_recall, avg_latency, avg_vram

def benchmark_yolov8(model, dataset, device):
    """Benchmarks YOLOv8-Seg latency, VRAM usage, and metrics per frame."""
    frame_results = []
    
    if device.type != 'cpu':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device=device)
    
    for i in range(len(dataset)):
        img, true_mask, img_path = dataset[i]
        
        torch.cuda.synchronize()
        start_time = time.time()
        
        # verbose=False reduces terminal output spam
        results = model(img, device=device, verbose=False)
        
        torch.cuda.synchronize()
        latency = (time.time() - start_time) * 1000
        
        if device.type != 'cpu':
            vram_usage = torch.cuda.max_memory_allocated(device=device) / (1024 ** 2)
        else:
            vram_usage = 0.0
            
        # Extract segmentation mask from YOLO results
        pred_mask = np.zeros_like(true_mask)
        if results[0].masks is not None:
            masks_data = results[0].masks.data.cpu().numpy()
            if len(masks_data) > 0:
                # Combine masks for a simple tool vs background evaluation
                combined_mask = np.any(masks_data > 0.5, axis=0).astype(np.uint8)
                combined_mask = cv2.resize(combined_mask, (true_mask.shape[1], true_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
                pred_mask = combined_mask
                
        iou, dice, precision, recall = calculate_metrics(pred_mask, true_mask)
        
        video_name = Path(img_path).parent.name if img_path != "dummy" else "dummy_video"
        frame_name = Path(img_path).name if img_path != "dummy" else f"dummy_frame_{i}"
        
        frame_results.append({
            "Video": video_name,
            "Frame": frame_name,
            "Latency_ms": latency,
            "VRAM_MB": vram_usage,
            "IoU": iou,
            "Dice": dice,
            "Precision": precision,
            "Recall": recall
        })
        
    df = pd.DataFrame(frame_results)
    avg_latency = df["Latency_ms"].mean() if not df.empty else 0.0
    avg_vram = df["VRAM_MB"].max() if not df.empty else 0.0
    avg_iou = df["IoU"].mean() if not df.empty else 0.0
    avg_dice = df["Dice"].mean() if not df.empty else 0.0
    avg_precision = df["Precision"].mean() if not df.empty else 0.0
    avg_recall = df["Recall"].mean() if not df.empty else 0.0
    
    return df, avg_iou, avg_dice, avg_precision, avg_recall, avg_latency, avg_vram

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Benchmarking initialized on device: {device}")
    
    # Resolve data_dir absolutely relative to the project root (parent of src/)
    data_dir = Path(__file__).resolve().parent.parent / "data"
    image_paths = sorted([str(p) for p in data_dir.rglob('*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg'] and 'mask' not in p.name.lower()])
    if not image_paths:
        print(f"Warning: No images found in {data_dir}. Please extract the data there.")
        print("Using 5 dummy images for the benchmark test run.")
        
    dataset = CholecSeg8kDataset(data_dir, image_size=(640, 640))
    if len(dataset) == 0:
        dataset.image_paths = ["dummy"] * 5
        dataset.mask_paths = ["dummy"] * 5
    
    mlflow.set_experiment("Surgical_Tool_Segmentation_Benchmark")
    
    # ---------------------------------------------------------
    # 1. Benchmark UNet
    # ---------------------------------------------------------
    print("\n--- Loading Pre-trained UNet ---")
    # Using a widely available Pre-trained UNet from PyTorch Hub
    # You can replace this with your own fine-tuned weights:
    # unet_model = YourUNetClass()
    # unet_model.load_state_dict(torch.load('models/unet_best.pth'))
    try:
        unet_model = torch.hub.load('milesial/Pytorch-UNet', 'unet_carvana', pretrained=True, scale=0.5, trust_repo=True)
        unet_model.to(device)
        
        print("Benchmarking UNet...")
        unet_df, unet_iou, unet_dice, unet_precision, unet_recall, unet_latency, unet_vram = benchmark_unet(unet_model, dataset, device)
        print(f"UNet -> mIoU: {unet_iou:.4f}, Dice: {unet_dice:.4f}, Latency: {unet_latency:.2f} ms")
        
        with mlflow.start_run(run_name="UNet_Pretrained"):
            mlflow.set_tag("model", "UNet")
            mlflow.log_param("model_name", "UNet_Carvana_Pretrained")
            mlflow.log_param("resolution", "640x640")
            mlflow.log_metric("mIoU", unet_iou)
            mlflow.log_metric("Dice", unet_dice)
            mlflow.log_metric("Precision", unet_precision)
            mlflow.log_metric("Recall", unet_recall)
            mlflow.log_metric("latency_ms", unet_latency)
            mlflow.log_metric("vram_usage_mb", unet_vram)
            
            # Save and log detailed dataframe and video summaries
            unet_df.to_csv("unet_detailed_frame_metrics.csv", index=False)
            mlflow.log_artifact("unet_detailed_frame_metrics.csv")
            
            video_summary = unet_df.groupby("Video").mean(numeric_only=True)
            video_summary.to_csv("unet_video_summary.csv")
            mlflow.log_artifact("unet_video_summary.csv")
            
        del unet_model
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Failed to run UNet benchmark: {e}")
    
    # ---------------------------------------------------------
    # 2. Benchmark YOLOv8-Seg
    # ---------------------------------------------------------
    print("\n--- Loading YOLOv8-Seg ---")
    # Initialize YOLOv8 segmentation model
    yolo_model = YOLO("yolov8n-seg.pt")
    yolo_model.to(device)
    
    print("Benchmarking YOLOv8-Seg...")
    yolo_df, yolo_iou, yolo_dice, yolo_precision, yolo_recall, yolo_latency, yolo_vram = benchmark_yolov8(yolo_model, dataset, device)
    print(f"YOLOv8 -> mIoU: {yolo_iou:.4f}, Dice: {yolo_dice:.4f}, Latency: {yolo_latency:.2f} ms")
    
    with mlflow.start_run(run_name="YOLOv8n-Seg"):
        mlflow.set_tag("model", "YOLOv8")
        mlflow.log_param("model_name", "yolov8n-seg")
        mlflow.log_param("resolution", "640x640")
        mlflow.log_metric("mIoU", yolo_iou)
        mlflow.log_metric("Dice", yolo_dice)
        mlflow.log_metric("Precision", yolo_precision)
        mlflow.log_metric("Recall", yolo_recall)
        mlflow.log_metric("latency_ms", yolo_latency)
        mlflow.log_metric("vram_usage_mb", yolo_vram)
        
        # Save and log detailed dataframe and video summaries
        yolo_df.to_csv("yolo_detailed_frame_metrics.csv", index=False)
        mlflow.log_artifact("yolo_detailed_frame_metrics.csv")
        
        video_summary = yolo_df.groupby("Video").mean(numeric_only=True)
        video_summary.to_csv("yolo_video_summary.csv")
        mlflow.log_artifact("yolo_video_summary.csv")

if __name__ == "__main__":
    main()
