# Has model inference utilities for Hyalinosis Segmentation and functions to load model, run inference, and save predictions.

import os
import csv
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import warnings
warnings.filterwarnings("ignore")

from hyalseg.bin.utils import load_checkpoint_from_uid, get_pred, create_dir
from hyalseg.models.efficientnet_unet import EfficientNetB2UNetAttention
from hyalseg.models.dataset import HyalinosisDataset
from hyalseg.utils import uploadHyalinosisAnnotations
from hyalseg.config import IMAGE_WIDTH, IMAGE_HEIGHT, PREDICTION_CONFIDENCE_FILENAME

def get_device():
    """Get available device (CUDA or CPU)"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_model(device, learning_rate, file_path):
    """
    Load EfficientNet-B2 U-Net model from checkpoint.
    Args:
        device: Device to load model on
        learning_rate: Learning rate for optimizer
        file_path: Path to model checkpoint
    Returns:
        tuple: (model, optimizer, metrics)
    """
    model = EfficientNetB2UNetAttention(num_classes=1, pretrained=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model, optimizer, metrics = load_checkpoint_from_uid(model, optimizer, file_path=file_path)
    return model, optimizer,metrics

def evaluate(gc, item_id, dataset_path, model_file_path, box_coords_dict, threshold=0.5, save_overlays=True, method='basic'):
    """
    Run inference on cropped artery images.
    """
    time_taken = []
    eval_count = 0
    confidence_scores = {}
    device = get_device()
    
    # Load model
    model, optim, metrics = get_model(device, learning_rate=1e-4, file_path=model_file_path)
    model.eval()
    
    # Load dataset
    dataset = HyalinosisDataset(os.path.join(dataset_path, 'images'))
    print(f"Evaluation dataset {dataset.uid} loaded with {len(dataset)} images")
    
    with torch.no_grad():
        for idx, (image, name) in enumerate(dataset):
            image = image.to(device).float().unsqueeze(0)
            
            st = time.time()
            logit = model(image)
            logit = F.sigmoid(logit)
            time_taken.append(time.time() - st)
            
            pred = get_pred(logit, method, threshold=threshold)

            # Debug: Check if prediction has any positive values
            positive_pixels = torch.sum(pred > 0).item()
            print(f"Image {name}: {positive_pixels} positive pixels out of {pred.numel()}")

            # Real model confidence: mean predicted probability inside the
            # segmented region, computed from the pre-threshold sigmoid output
            # before it is discarded by binarization.
            mask = pred.bool()
            if mask.any():
                confidence_scores[name] = round(logit[mask].mean().item(), 4)
            else:
                confidence_scores[name] = 0.0

            if save_overlays:
                save_path = save_prediction(pred, name, os.path.join(dataset_path, 'predictions'), box_coords_dict)
                eval_count += 1

    print(f"Time taken to evaluate {eval_count} images: {np.mean(time_taken):0.4f} seconds")
    print(f"Predictions saved at {save_path}")

    if save_overlays and confidence_scores:
        save_confidence_scores(confidence_scores, os.path.join(dataset_path, 'predictions'))

    # Upload annotations to DSA
    # uploadHyalinosisAnnotations(gc, item_id, dataset_path, box_coords_dict)
    
    # Generate overlays if requested
    if save_overlays:
        print(f"Predictions saved at {os.path.join(dataset_path, 'predictions')}")
        overlay_files = generate_overlays(dataset_path)
        print(f"Generated overlays: {overlay_files}")
        uploadHyalinosisAnnotations(gc, item_id, dataset_path, box_coords_dict)

def generate_overlays(dataset_path):
    """
    Generate overlay visualizations of predictions.
    Args:
        dataset_path: Path to dataset directory
    """
    create_dir(os.path.join(dataset_path, 'overlays'))
    if len(os.listdir(os.path.join(dataset_path, 'images'))) != len(os.listdir(os.path.join(dataset_path, 'predictions'))):
        print("Images and predictions count mismatch. Skipping overlay generation...")
        return
    image_list = os.listdir(os.path.join(dataset_path, 'images'))
    try:
        created_overlays = []
        for file in image_list:
            image = cv2.imread(os.path.join(dataset_path, 'images', file), cv2.IMREAD_COLOR)
            image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
            pred = cv2.imread(os.path.join(dataset_path, 'predictions', file), cv2.IMREAD_GRAYSCALE)
            pred = cv2.resize(pred, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)

            overlay = create_overlay(image, pred)
            file = cv2.imwrite(os.path.join(dataset_path, 'overlays', file), overlay)
            print(f"Overlay saved: {file}")
            created_overlays.append(file)
        print(f"Overlays generated at {os.path.join(dataset_path, 'overlays')}")
        print(f'overlays: {created_overlays}')
        print(f"Generated {len(created_overlays)} overlays.")
        print("All overlays generated successfully.")
        return created_overlays

    except Exception as e:
        print(f"Error generating overlays: {e}")

def create_overlay(image, mask, alpha=0.5):
    """
    Create overlay of image and mask.
    Args:
        image: Original image
        mask: Prediction mask
        alpha: Transparency factor
    Returns:
        numpy.ndarray: Overlay image
    """
    if len(mask.shape) == 2:
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    
    overlay = cv2.addWeighted(image, alpha, mask, (1 - alpha), 0)
    return overlay

def save_confidence_scores(confidence_scores: dict, save_path: str):
    """
    Persist per-image model confidence (mean predicted probability inside the
    segmented region) alongside the saved binary masks, since the raw
    probability map is discarded once the mask is thresholded and written
    to disk.
    Args:
        confidence_scores: Mapping of image name to confidence score
        save_path: Directory containing the saved predictions
    """
    create_dir(save_path)
    csv_path = os.path.join(save_path, PREDICTION_CONFIDENCE_FILENAME)
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['name', 'confidence'])
        for name, confidence in confidence_scores.items():
            writer.writerow([name, confidence])

def save_prediction(logit, name, save_path, box_coords_dict: dict):
    """
    Save prediction mask resized to original dimensions.
    Args:
        logit: Model output (after sigmoid, should already be thresholded)
        name: Image name
        save_path: Directory to save predictions
        box_coords_dict: Dictionary with bounding box coordinates
    """
    logit = logit.cpu().detach().numpy()
    logit = (logit * 255).astype(np.uint8)
    logit = logit.reshape(logit.shape[2], logit.shape[3])  # (H, W)
    
    root = name
    bbox = box_coords_dict[root]
    
    orig_w = bbox["xmax"] - bbox["xmin"]
    orig_h = bbox["ymax"] - bbox["ymin"]
    
    logit_resized = cv2.resize(logit, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    create_dir(save_path)
    try:
        cv2.imwrite(os.path.join(save_path, name), logit_resized)
        return save_path
    except Exception as e:
        print(f"Error saving prediction {name}: {e}")