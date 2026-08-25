# Has model inference utilities for Hyalinosis Segmentation and functions to load model, run inference, and save predictions.

import os
import csv
import time
import logging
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

logger = logging.getLogger(__name__)

def get_device(require_gpu: bool = False):
    """
    Get available device (CUDA or CPU).
    Args:
        require_gpu: If True and CUDA is unavailable, raise instead of
            silently falling back to CPU (GPU/CPU float ops aren't
            bit-identical, so a silent fallback causes run-to-run metric drift).
    """
    if torch.cuda.is_available():
        logger.info(f"Using GPU for inference: {torch.cuda.get_device_name(0)}")
        return torch.device('cuda')
    if require_gpu:
        raise RuntimeError("require_gpu was set but CUDA is not available on this machine/container.")
    logger.info("CUDA not available; falling back to CPU for inference")
    return torch.device('cpu')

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

def evaluate(gc, item_id, dataset_path, model_file_path, box_coords_dict, threshold=0.5, save_overlays=True, method='basic', require_gpu=False):
    """
    Run inference on cropped artery images.
    Args:
        require_gpu: If True, raise instead of silently falling back to CPU when CUDA is unavailable.
    """
    time_taken = []
    eval_count = 0
    confidence_scores = {}
    device = get_device(require_gpu=require_gpu)
    
    # Load model
    model, optim, metrics = get_model(device, learning_rate=1e-4, file_path=model_file_path)
    model.eval()
    
    # Load dataset
    dataset = HyalinosisDataset(os.path.join(dataset_path, 'images'))
    logger.info(f"Evaluation dataset '{dataset.uid}' loaded with {len(dataset)} image(s) from '{dataset_path}'")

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
            logger.info(f"Image '{name}': {positive_pixels} positive pixels out of {pred.numel()}")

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

    logger.info(f"Evaluated {eval_count} image(s) in {np.sum(time_taken):0.4f}s (avg {np.mean(time_taken):0.4f}s/image)")
    if save_overlays:
        logger.info(f"Predictions saved at '{save_path}'")

    if save_overlays and confidence_scores:
        save_confidence_scores(confidence_scores, os.path.join(dataset_path, 'predictions'))

    # Upload annotations to DSA
    # uploadHyalinosisAnnotations(gc, item_id, dataset_path, box_coords_dict)
    
    upload_folder = 'predictions'

    # Generate overlays if requested
    if save_overlays:
        overlay_files = generate_overlays(dataset_path)
        logger.info(f"Generated {len(overlay_files) if overlay_files else 0} overlay(s): {overlay_files}")
        if overlay_files:
            upload_folder = 'overlays'

    # Upload overlays (preferred) or fallback to masks. Both are aligned to
    # the same crop bbox dimensions as raw crops.
    uploadHyalinosisAnnotations(
        gc,
        item_id,
        dataset_path,
        box_coords_dict,
        upload_folder=upload_folder
    )

def generate_overlays(dataset_path):
    """
    Generate overlay visualizations of predictions.
    Args:
        dataset_path: Path to dataset directory
    """
    create_dir(os.path.join(dataset_path, 'overlays'))
    image_list = [f for f in os.listdir(os.path.join(dataset_path, 'images')) if f.endswith('.webp')]
    prediction_list = [f for f in os.listdir(os.path.join(dataset_path, 'predictions')) if f.endswith('.webp')]
    common_files = sorted(set(image_list) & set(prediction_list))
    if not common_files:
        logger.warning("No matching image/prediction pairs found; skipping overlay generation")
        return
    try:
        created_overlays = []
        for file in common_files:
            image = cv2.imread(os.path.join(dataset_path, 'images', file), cv2.IMREAD_COLOR)
            pred = cv2.imread(os.path.join(dataset_path, 'predictions', file), cv2.IMREAD_GRAYSCALE)

            if image is None or pred is None:
                logger.warning(f"Skipping overlay for '{file}': failed to load image or prediction from disk.")
                continue

            # Ensure mask and raw crop have identical size for pixel-perfect alignment.
            if pred.shape[:2] != image.shape[:2]:
                pred = cv2.resize(pred, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

            overlay = create_overlay(image, pred)
            is_saved = cv2.imwrite(os.path.join(dataset_path, 'overlays', file), overlay)
            if is_saved:
                created_overlays.append(file)
            else:
                logger.warning(f"Failed to save overlay for '{file}'")
        logger.info(f"Generated {len(created_overlays)}/{len(common_files)} overlay(s) at '{os.path.join(dataset_path, 'overlays')}': {created_overlays}")
        return created_overlays

    except Exception as e:
        logger.error(f"Error generating overlays: {e}", exc_info=True)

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
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    overlay = image.copy()
    mask_pixels = mask > 0
    if np.any(mask_pixels):
        color_layer = np.full_like(image, (90, 200, 60))  # Green mask overlay (BGR)
        blended = cv2.addWeighted(image, 1 - alpha, color_layer, alpha, 0)
        overlay[mask_pixels] = blended[mask_pixels]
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
        logger.error(f"Error saving prediction '{name}' to '{save_path}': {e}", exc_info=True)
        return None