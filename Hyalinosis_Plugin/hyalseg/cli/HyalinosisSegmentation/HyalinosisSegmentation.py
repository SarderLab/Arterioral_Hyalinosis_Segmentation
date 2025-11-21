"""
Hyalinosis Segmentation Plugin - Main Entry Point

This plugin performs automated segmentation of arteriolar hyalinosis in whole slide images.
It processes point annotations marking arteries, crops regions, runs deep learning inference,
and calculates quantitative metrics.
"""

import os
import csv
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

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
from hyalseg.bin.get_prediction import evaluate
from hyalseg.bin.evaluate_csv import evaluateCSV
from hyalseg.bin.utils import create_dir
from hyalseg.utils import getItemId, get_local_file_path
from hyalseg.config import (
    POINT_ANNOTATION_NAME,
    ARTERY_POLYGON_ANNOTATION_NAME,
    BBOX_INFO_FILE,
    IMAGES_FOLDER_NAME
)


def process_csv_and_generate_crops(
    gc: girder_client.GirderClient,
    svs_file_path: str,
    item_id: str,
    dataset_dir: str,
    annotation_name_points: str,
    annotation_name_artery_polygons: str,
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
        # Get artery polygon annotations (artery boundaries)
        artery_polygons = []
        annotation_id_polygons = get_annotation_id(gc, item_id, annotation_name_artery_polygons)
        elements_polygons = get_annotation_elements(gc, annotation_id_polygons)
        labels_polygons = process_annotation_elements(elements_polygons)
        artery_polygons.extend([
            Polygon(poly) for polys in labels_polygons.values() 
            for poly in polys if len(poly) >= 4
        ])
        
        # Get point annotations (marking artery locations for hyalinosis detection)
        annotation_id_points = get_annotation_id(gc, item_id, annotation_name_points)
        elements_points = get_annotation_elements(gc, annotation_id_points)
        points = process_point_annotation_elements(elements_points)
        
        # Process each point annotation
        for point_index, point in enumerate(points):
            closest_artery_poly = find_closest_artery_to_point(point, artery_polygons)
            
            if closest_artery_poly:
                base_filename = f"{os.path.splitext(item_name)[0]}_point{point_index}"
                create_dir(os.path.join(dataset_dir, IMAGES_FOLDER_NAME))
                output_cropped_path = os.path.join(
                    dataset_dir, 
                    IMAGES_FOLDER_NAME, 
                    f"{base_filename}_cropped.png"
                )
                
                # Crop and save artery region
                xmin, ymin, xmax, ymax = save_cropped_artery_image(
                    svs_file_path,
                    closest_artery_poly,
                    output_cropped_path,
                    save_flag,
                    margin=artery_margin
                )
                
                box_coords.append([item_name, point_index, xmin, ymin, xmax, ymax])
                box_coords_dict[f"{base_filename}_cropped.png"] = {
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax
                }
            else:
                print(f"No artery found close to point {point_index} for item {item_name}")
    
    except ValueError as e:
        print(f"Error processing {item_id}: {e}")
    
    # Write bounding box coordinates to CSV
    output_csv_path = os.path.join(dataset_dir, BBOX_INFO_FILE)
    with open(output_csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Slide Name', 'Cropped Artery Index', 'Xmin', 'Ymin', 'Xmax', 'Ymax'])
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
        annotation_name_points=POINT_ANNOTATION_NAME, 
        annotation_name_artery_polygons=ARTERY_POLYGON_ANNOTATION_NAME, 
        artery_margin=artery_margin
    )
    
    # Run model inference
    evaluate(gc, ip_img_itemId, dataset_dir, model_file_path=model_file_path, box_coords_dict=box_coords_dict)
    
    # Calculate metrics and upload results
    evaluateCSV(gc, ip_img_itemId, output_csv_path, svs_file_path, dataset_dir)