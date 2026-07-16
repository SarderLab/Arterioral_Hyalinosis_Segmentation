# Has metrics calculation and CSV generation for Hyalinosis Segmentation and also functions to calculate hyalinosis area, percentage, thickness and generate results.

import os
import csv
import pandas as pd
import numpy as np
import cv2
import skimage.morphology as skm
from hyalseg.config import PREDICTIONS_FOLDER_NAME, RESULT_XLSX_FILENAME, HYALINOSIS_XLSX_COLNAMES, IMAGE_WIDTH, IMAGE_HEIGHT, PREDICTION_CONFIDENCE_FILENAME
from girder_client import GirderClient

def evaluateCSV(gc: GirderClient, item_id: str, csv_path: str, svs_file_path: str, dataset_path: str) -> None:
    """
    Generate results CSV with hyalinosis metrics.
    Args:
        gc: Girder client object
        item_id: Item ID of the SVS image
        csv_path: CSV file with bounding box info
        svs_file_path: Local path to SVS image
        dataset_path: Base path for accessing files
    """
    idx = 0
    logs = []
    pred_path = os.path.join(dataset_path, PREDICTIONS_FOLDER_NAME)
    item_name = os.path.basename(svs_file_path)
    base_name = os.path.splitext(item_name)[0]
    confidence_scores = load_confidence_scores(pred_path)

    try:
        with open(csv_path, 'r') as csvfile:
            reader = csv.reader(csvfile)
            next(reader)  # Skip header
            data = list(reader)
            for row in data:
                if if_prediction_exists(pred_path, base_name, int(row[1])):
                    pred, cropped_item_name = load_prediction(pred_path, base_name, int(row[1]))
                    
                    # Extract coordinates
                    x1, y1, x2, y2 = int(row[2]), int(row[3]), int(row[4]), int(row[5])
                    crop_width = x2 - x1
                    crop_height = y2 - y1
                    
                    # Calculate hyalinosis metrics with original crop dimensions
                    hyalinosis_area, total_artery_area, is_mask_complete = get_hyalinosis_area(pred, crop_width, crop_height)
                    hyalinosis_percentage = get_hyalinosis_percentage(hyalinosis_area, total_artery_area)
                    mean_thickness = calc_thickness(pred) if hyalinosis_area else 0
                    confidence = confidence_scores.get(cropped_item_name, "N/A")
                    
                    logs.append([
                        idx,
                        item_name,
                        cropped_item_name,
                        int(row[1]),
                        x1, y1, x2, y2,
                        hyalinosis_area if hyalinosis_area else "N/A",
                        hyalinosis_percentage,
                        total_artery_area if total_artery_area else "N/A",
                        mean_thickness,
                        is_mask_complete,
                        confidence
                    ])
                    idx += 1
        # Save to Excel
        log_df = pd.DataFrame(logs, columns=HYALINOSIS_XLSX_COLNAMES)
        save_path = os.path.join(dataset_path, RESULT_XLSX_FILENAME)
        log_df.to_excel(save_path, index=False)

        # Upload to DSA
        gc.uploadFileToItem(itemId=item_id, filepath=save_path)
        print(f"Results saved and uploaded: {save_path}")
    except Exception as e:
        raise e

def load_confidence_scores(pred_path):
    """
    Load per-image model confidence scores written during inference
    (mean predicted probability inside the segmented region, computed
    before the probability map was discarded by binarization).
    Args:
        pred_path: Directory containing the saved predictions
    Returns:
        dict: Mapping of image name to confidence score
    """
    confidence_path = os.path.join(pred_path, PREDICTION_CONFIDENCE_FILENAME)
    if not os.path.exists(confidence_path):
        return {}
    with open(confidence_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        return {name: float(confidence) for name, confidence in reader}

def get_hyalinosis_percentage(hyalinosis_area, total_area):
    """Calculate hyalinosis percentage"""
    if hyalinosis_area is not None and total_area is not None and total_area > 0:
        return round((hyalinosis_area / total_area) * 100, 4)
    return "N/A"

def if_prediction_exists(pred_path, basename, point_index):
    """Check if prediction file exists"""
    expected_name = basename + f"_point{point_index}_cropped_artery.webp"
    return os.path.exists(os.path.join(pred_path, expected_name)) or \
           any([basename in item for item in os.listdir(pred_path)])

def load_prediction(pred_path, basename, point_index):
    """Load and preprocess prediction mask"""
    item_png_name = basename + f"_point{point_index}_cropped_artery.webp"
    pred_file_path = os.path.join(pred_path, item_png_name)
    pred = cv2.imread(pred_file_path, cv2.IMREAD_GRAYSCALE)
    pred = cv2.resize(pred, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    pred = (pred > 127).astype(np.uint8)
    return pred, item_png_name

def get_hyalinosis_area(pred, crop_width, crop_height, area_threshold=100):
    """
    Calculate hyalinosis area from prediction mask.
    Args:
        pred: Binary prediction mask (resized to IMAGE_WIDTH x IMAGE_HEIGHT)
        crop_width: Original crop width in pixels
        crop_height: Original crop height in pixels
        area_threshold: Minimum area to consider valid
    Returns:
        tuple: (hyalinosis_area, total_artery_area, is_mask_complete)
    """
    contour_img = pred.copy()
    is_mask_complete = True
    
    # Calculate total artery area from original crop dimensions
    total_artery_area = crop_width * crop_height
    
    # Calculate area scaling factor from 800x800 to original crop size
    area_scale_factor = (crop_width / IMAGE_WIDTH) * (crop_height / IMAGE_HEIGHT)
    
    try:
        contours, hierarchy = cv2.findContours(contour_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            areas = np.array([cv2.contourArea(cntr) for cntr in contours])
    
            # Filter by threshold
            valid_areas = areas[areas > area_threshold]
            
            if len(valid_areas) > 0:
                # Sum detected hyalinosis areas in 800x800 space
                hyalinosis_area_resized = np.sum(valid_areas)
                # Scale back to original crop space
                hyalinosis_area = hyalinosis_area_resized * area_scale_factor
                return hyalinosis_area, total_artery_area, is_mask_complete
            else:
                is_mask_complete = False
                return None, None, is_mask_complete
        else:
            is_mask_complete = False
            return None, None, is_mask_complete
            
    except Exception as e:
        print(f"Error calculating areas: {e}")
        return None, None, False

def calc_thickness(img):
    """
    Calculate mean thickness of segmented region.
    Args:
        img: Binary mask 
    Returns:
        float: Mean thickness in pixels
    """
    distance = img.copy()
    distance = cv2.distanceTransform(img, distanceType=cv2.DIST_L2, maskSize=5).astype(np.float32)
    
    binary = img.copy()
    binary = img.astype(np.float32) / 255
    skeleton = skm.skeletonize(img).astype(np.float32)
    
    thickness_vals = cv2.multiply(distance, skeleton)
    thickness_vals = thickness_vals[skeleton != 0]
    
    return round(2 * np.mean(thickness_vals), 4) if len(thickness_vals) > 0 else 0