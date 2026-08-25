"""
Hyalinosis Segmentation Plugin - Main Entry Point

This plugin performs automated segmentation of arteriolar hyalinosis in whole slide images.
It processes point annotations marking arteries, crops regions, runs deep learning inference,
and calculates quantitative metrics.
"""

import os
import csv
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import cv2
import numpy as np
import girder_client
from ctk_cli import CLIArgumentParser

from shapely.geometry import Polygon
from hyalseg.bin.download_files import check_and_download_files
from hyalseg.bin.artery_cropping import (
    get_annotation_id,
    get_annotation_elements, 
    process_point_annotation_elements,
    process_annotation_elements,
    find_closest_artery_to_point,
    save_cropped_artery_image
)
from hyalseg.bin.get_predictions import evaluate
from hyalseg.bin.evaluate_csv import evaluateCSV
from hyalseg.bin.utils import create_dir
from hyalseg.utils import getItemId, get_local_file_path
from hyalseg.config import (
    POINT_ANNOTATION_NAME,
    ARTERY_POLYGON_ANNOTATION_NAME,
    BBOX_INFO_FILE,
    IMAGES_FOLDER_NAME
)

logger = logging.getLogger(__name__)

def get_polygon_axis_lengths(polygon: Polygon):
    """
    Compute the major and minor axis lengths (raw px) of a polygon's
    best-fit ellipse (least-squares fit via cv2.fitEllipse), matching the
    moment-based Major/Minor Axis Length convention. Falls back to the
    minimum-area bounding rectangle for degenerate polygons with fewer than
    5 exterior points, since fitEllipse requires at least 5.
    Args:
        polygon: Shapely Polygon (artery cross-section boundary)
    Returns:
        tuple: (major_axis_length, minor_axis_length) in pixels
    """
    coords = np.array(polygon.exterior.coords, dtype=np.float32)
    if len(coords) < 5:
        (_, _), (w, h), _ = cv2.minAreaRect(coords)
        return max(w, h), min(w, h)
    (_, _), (d1, d2), _ = cv2.fitEllipse(coords)
    return max(d1, d2), min(d1, d2)

def process_csv_and_generate_crops(
    gc: girder_client.GirderClient,
    svs_file_path: str,
    item_id: str,
    dataset_dir: str,
    annotation_name_hyalinosis: str,
    annotation_name_arteries: str,
    artery_margin: int,
    save_flag: bool = True
):
    """
    Process annotations and generate cropped artery images.
    This function:
    1. Extracts artery polygon annotations (ground truth artery boundaries)
    2. Extracts point annotations (where to look for hyalinosis)
    3. For each point, finds the closest artery polygon
    4. Crops the artery region with specified margin
    5. Saves bounding box coordinates for later reconstruction
    
    Args:
        gc: Authenticated Girder client
        svs_file_path: Path to downloaded WSI file
        item_id: Girder item ID for the WSI
        dataset_dir: Directory to save cropped images
        annotation_name_points: Name of point annotation (Hyalinosis_Point)
        annotation_name_artery_polygons: Name of artery polygon annotation (artery/arterioles)
        artery_margin: Margin in pixels around arteries
        save_flag: Whether to save cropped images
        
    Returns:
        tuple: (output_csv_path, box_coords_dict)
            - output_csv_path: Path to CSV with bounding box coordinates
            - box_coords_dict: Dictionary mapping filenames to bbox coords
    """
    box_coords = []
    box_coords_dict = {}
    item_name = os.path.basename(svs_file_path)
    try:
        artery_polygons = []
        annotation_id_arteries = get_annotation_id(gc, item_id, annotation_name_arteries)
        elements_arteries = get_annotation_elements(gc, annotation_id_arteries)
        labels_arteries = process_annotation_elements(elements_arteries)
        artery_polygons.extend([Polygon(poly) for polys in labels_arteries.values() for poly in polys if len(poly) >= 4])

        annotation_id_hyalinosis = get_annotation_id(gc, item_id, annotation_name_hyalinosis)
        elements_intima = get_annotation_elements(gc, annotation_id_hyalinosis)
        points_intima = process_point_annotation_elements(elements_intima)

        for point_index, point in enumerate(points_intima):
            closest_artery_poly = find_closest_artery_to_point(point, artery_polygons)

            if closest_artery_poly:
                base_filename = f"{os.path.splitext(item_name)[0]}_point{point_index}"
                create_dir(os.path.join(dataset_dir, IMAGES_FOLDER_NAME))
                output_cropped_path = os.path.join(dataset_dir, IMAGES_FOLDER_NAME, f"{base_filename}_cropped_artery.webp")

                xmin, ymin, xmax, ymax = save_cropped_artery_image(svs_file_path, closest_artery_poly, output_cropped_path, save_flag, margin=artery_margin)
                # True annotated artery cross-section area, as opposed to the
                # padded rectangular crop bbox (xmax-xmin)*(ymax-ymin) below.
                artery_polygon_area = closest_artery_poly.area
                # Major/minor axis length (raw px) of the polygon's minimum-area
                # bounding rectangle, matching itseg's Major/Minor Axis Length columns.
                major_axis_length, minor_axis_length = get_polygon_axis_lengths(closest_artery_poly)
                # Exterior boundary coords in original WSI space, flattened to
                # "x1,y1;x2,y2;..." so they round-trip through the plain-text
                # bbox CSV alongside the scalar columns.
                polygon_coords_str = ";".join(
                    f"{x:.2f},{y:.2f}" for x, y in closest_artery_poly.exterior.coords
                )
                box_coords.append([item_name, point_index, xmin, ymin, xmax, ymax, artery_polygon_area, major_axis_length, minor_axis_length, polygon_coords_str])
                box_coords_dict[f"{base_filename}_cropped_artery.webp"] = {
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax":xmax,
                    "ymax":ymax,
                    "artery_polygon_area_pix2": artery_polygon_area,
                    "major_axis_length_pix": major_axis_length,
                    "minor_axis_length_pix": minor_axis_length,
                    "artery_polygon_coords": list(closest_artery_poly.exterior.coords)
                }
            else:
                logger.warning(f"No artery found close to the point at index {point_index} for item '{item_name}' (item {item_id}).")

    except ValueError as e:
        logger.error(f"Error processing item {item_id} ('{item_name}'): {e}", exc_info=True)

    # Write box coordinates to CSV
    output_csv_path = os.path.join(dataset_dir,BBOX_INFO_FILE)
    with open(output_csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Slide Name', 'Cropped Artery Index', 'Xmin', 'Ymin', 'Xmax', 'Ymax', 'Artery Polygon Area (pix2)', 'Major Axis Length', 'Minor Axis Length', 'Artery Polygon Coords'])
        writer.writerows(box_coords)
    return output_csv_path, box_coords_dict

if __name__ == '__main__':
    args = CLIArgumentParser().parse_args()
    
    # Get input parameters
    ip_img_fid = args.file_id
    artery_margin = int(args.artery_cropping_margin)
    
    # Initialize Girder client
    gc = None
    if args.girderApiUrl and args.girderToken:
        gc = girder_client.GirderClient(apiUrl=str(args.girderApiUrl))
        gc.setToken(str(args.girderToken))
    else:
        raise ValueError("API URL and Token are required.")
    
    # Get item ID and download WSI
    ip_img_itemId = getItemId(gc, file_id=ip_img_fid)
    svs_file_path = check_and_download_files(item_id=ip_img_itemId, file_id=ip_img_fid, gc=gc)
    dataset_dir = get_local_file_path()
    
    # Get model file path
    model_file_path = args.model_file
    if not model_file_path:
        raise ValueError("Model file cannot be empty")
    
    # Process annotations and generate crops
    output_csv_path, box_coords_dict = process_csv_and_generate_crops(
        gc, 
        svs_file_path=svs_file_path, 
        item_id=ip_img_itemId, 
        dataset_dir=dataset_dir, 
        annotation_name_hyalinosis=POINT_ANNOTATION_NAME, 
        annotation_name_arteries=ARTERY_POLYGON_ANNOTATION_NAME, 
        artery_margin=artery_margin
    )
    
    # Run model inference
    require_gpu = bool(getattr(args, 'require_gpu', False))
    evaluate(gc, ip_img_itemId, dataset_dir, model_file_path=model_file_path, box_coords_dict=box_coords_dict, require_gpu=require_gpu)
    
    # Calculate metrics and upload results
    evaluateCSV(gc, ip_img_itemId, output_csv_path, svs_file_path, dataset_dir)