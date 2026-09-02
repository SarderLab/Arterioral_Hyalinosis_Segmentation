# Has metrics calculation and CSV generation for Hyalinosis Segmentation and also functions to calculate hyalinosis area, percentage, thickness and generate results.

import os
import csv
import logging
import pandas as pd
import numpy as np
import cv2
import skimage.morphology as skm
from shapely.geometry import Polygon
from hyalseg.config import PREDICTIONS_FOLDER_NAME, RESULT_XLSX_FILENAME, HYALINOSIS_XLSX_COLNAMES, IMAGE_WIDTH, IMAGE_HEIGHT, PREDICTION_CONFIDENCE_FILENAME

logger = logging.getLogger(__name__)

def evaluateCSV(client, item_id: str, csv_path: str, svs_file_path: str, dataset_path: str) -> None:
    """
    Generate results CSV with hyalinosis metrics.
    Args:
        client: storage_client.StorageClient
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
    logger.info(f"Starting results evaluation for '{item_name}' using bounding-box CSV '{csv_path}'")

    try:
        with open(csv_path, 'r') as csvfile:
            reader = csv.reader(csvfile)
            next(reader)  # Skip header
            data = list(reader)
            logger.info(f"Loaded {len(data)} bounding-box rows for '{item_name}'")
            for row in data:
                if if_prediction_exists(pred_path, base_name, int(row[1])):
                    pred, cropped_item_name = load_prediction(pred_path, base_name, int(row[1]))
                    
                    # Extract coordinates
                    x1, y1, x2, y2 = int(row[2]), int(row[3]), int(row[4]), int(row[5])
                    crop_width = x2 - x1
                    crop_height = y2 - y1
                    # Real annotated artery cross-section area (Shapely polygon .area),
                    # as opposed to total_artery_area below which is the padded crop
                    # bbox (crop_width * crop_height). Older bbox CSVs without this
                    # column still parse fine.
                    artery_polygon_area = float(row[6]) if len(row) > 6 else "N/A"
                    # Major/minor axis length (raw px) of the artery polygon's
                    # minimum-area bounding rectangle. Absent in bbox CSVs from
                    # before this rollout.
                    major_axis_length = float(row[7]) if len(row) > 7 else "N/A"
                    minor_axis_length = float(row[8]) if len(row) > 8 else "N/A"
                    # Artery polygon exterior coords in original WSI space, as
                    # written by HyalinosisSegmentation.py ("x1,y1;x2,y2;...").
                    # Absent in bbox CSVs from before this rollout.
                    polygon_coords_str = row[9] if len(row) > 9 else ""

                    # Calculate hyalinosis metrics with original crop dimensions
                    hyalinosis_area, total_artery_area, is_mask_complete = get_hyalinosis_area(pred, crop_width, crop_height)
                    hyalinosis_percentage = get_hyalinosis_percentage(hyalinosis_area, total_artery_area)
                    mean_thickness = calc_thickness(pred) if hyalinosis_area else 0
                    circumferential_coverage = get_circumferential_coverage(
                        pred, polygon_coords_str, x1, y1, crop_width, crop_height
                    )
                    confidence = confidence_scores.get(cropped_item_name, "N/A")
                    predicted_item_name = cropped_item_name.replace(
                        '_cropped_artery.webp', '_predicted_artery_image.webp'
                    )

                    logs.append([
                        idx,
                        item_name,
                        cropped_item_name,
                        predicted_item_name,
                        int(row[1]),
                        x1, y1, x2, y2,
                        hyalinosis_area if hyalinosis_area else "N/A",
                        hyalinosis_percentage,
                        total_artery_area if total_artery_area else "N/A",
                        artery_polygon_area,
                        mean_thickness,
                        is_mask_complete,
                        confidence,
                        major_axis_length,
                        minor_axis_length,
                        circumferential_coverage
                    ])
                    idx += 1
        # Save to Excel
        log_df = pd.DataFrame(logs, columns=HYALINOSIS_XLSX_COLNAMES)
        save_path = os.path.join(dataset_path, RESULT_XLSX_FILENAME)
        log_df.to_excel(save_path, index=False)

        # Upload to first-party storage
        client.upload_result_file(item_id, os.path.basename(save_path), save_path)
        logger.info(f"Results saved and uploaded: {save_path}")
    except Exception as e:
        logger.error(f"Failed to evaluate results for '{item_name}' (item {item_id}): {e}", exc_info=True)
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
        logger.error(f"Error calculating hyalinosis areas: {e}", exc_info=True)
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

def parse_polygon_coords(polygon_coords_str):
    """
    Parse the "x1,y1;x2,y2;..." exterior-coords string written by
    HyalinosisSegmentation.py back into a list of (x, y) tuples in original
    WSI space.
    Args:
        polygon_coords_str: Semicolon/comma-encoded coordinate string
    Returns:
        list[tuple[float, float]] or None if unparseable / degenerate
    """
    if not polygon_coords_str:
        return None
    try:
        pts = []
        for pair in polygon_coords_str.split(";"):
            if not pair:
                continue
            x_str, y_str = pair.split(",")
            pts.append((float(x_str), float(y_str)))
        return pts if len(pts) >= 3 else None
    except (ValueError, IndexError):
        return None

def get_circumferential_coverage(pred, polygon_coords_str, crop_x1, crop_y1, crop_width, crop_height,
                                   n_buckets=360, radial_band_px=15):
    """
    Fraction of the 360 degrees around the lumen centroid for which hyaline
    mask pixels are present within a radial band of the lumen boundary. This
    is distinct from area coverage: a thin ring all the way around scores
    high here even though its area fraction is small, and a thick one-sided
    patch scores low here even though its area fraction can be large.
    Args:
        pred: Binary hyaline prediction mask, already resized to
            IMAGE_WIDTH x IMAGE_HEIGHT (same space load_prediction produces)
        polygon_coords_str: Artery/lumen polygon exterior coords in original
            WSI pixel space, as written to the bbox CSV
        crop_x1, crop_y1: Crop origin (Xmin, Ymin) in original WSI space,
            i.e. the offset the polygon must be shifted by before scaling
        crop_width, crop_height: Original crop dimensions in WSI pixels,
            i.e. the scale factor between WSI space and the resized
            IMAGE_WIDTH x IMAGE_HEIGHT mask space
        n_buckets: Number of angle buckets spanning 360 degrees
        radial_band_px: Radial tolerance (in original WSI pixels) around the
            lumen boundary within which hyaline pixels count toward coverage
    Returns:
        float: Circumferential coverage percentage (0-100), or "N/A" if the
            lumen polygon is missing/degenerate
    """
    try:
        pts = parse_polygon_coords(polygon_coords_str)
        if pts is None or crop_width <= 0 or crop_height <= 0:
            return "N/A"

        scale_x = IMAGE_WIDTH / crop_width
        scale_y = IMAGE_HEIGHT / crop_height
        # Reproject lumen polygon from original WSI space into the same
        # resized mask space as `pred` (crop origin subtracted, then scaled).
        reproj = [((x - crop_x1) * scale_x, (y - crop_y1) * scale_y) for x, y in pts]
        polygon = Polygon(reproj)
        if not polygon.is_valid or polygon.area == 0:
            polygon = polygon.buffer(0)
        if polygon.is_empty or polygon.area == 0:
            return "N/A"
        if polygon.geom_type == "MultiPolygon":
            # A self-intersecting input polygon's buffer(0) fix can split it into disjoint pieces
            # instead of repairing it into one Polygon -- keep the largest piece rather than crashing
            # on .exterior below (confirmed in production: AttributeError: 'MultiPolygon' object has
            # no attribute 'exterior').
            polygon = max(polygon.geoms, key=lambda g: g.area)

        centroid = polygon.centroid
        cx, cy = centroid.x, centroid.y

        # Rasterize the lumen boundary and dilate it into a radial band,
        # scaled into mask space same as the polygon itself.
        boundary_mask = np.zeros(pred.shape[:2], dtype=np.uint8)
        exterior = np.asarray(polygon.exterior.coords, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(boundary_mask, [exterior], isClosed=True, color=1, thickness=1)

        avg_scale = (scale_x + scale_y) / 2.0
        band_radius = max(1, int(round(radial_band_px * avg_scale)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_radius + 1, 2 * band_radius + 1))
        band_mask = cv2.dilate(boundary_mask, kernel)

        hyaline_mask = (pred > 0).astype(np.uint8)
        restricted = hyaline_mask & band_mask

        ys, xs = np.nonzero(restricted)
        if len(xs) == 0:
            return 0.0

        angles = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360
        bucket_width = 360.0 / n_buckets
        buckets = np.minimum((angles / bucket_width).astype(int), n_buckets - 1)
        covered_buckets = np.unique(buckets)

        return round(100.0 * len(covered_buckets) / n_buckets, 4)
    except Exception as e:
        logger.error(f"Error calculating circumferential coverage: {e}", exc_info=True)
        return "N/A"