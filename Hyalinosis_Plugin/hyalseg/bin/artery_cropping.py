"""
Artery cropping utilities for Hyalinosis Segmentation
Functions to extract annotations, match points to polygons, and crop WSI regions.
"""

import numpy as np
import cv2
import tiffslide
from shapely.geometry import Point, Polygon


def get_annotation_id(gc, item_id, annotation_name):
    """
    Get the annotation ID for a given annotation name.
    
    Args:
        gc: Girder client
        item_id: Item ID of the WSI
        annotation_name: Name of the annotation to find
        
    Returns:
        str: Annotation ID
        
    Raises:
        ValueError: If annotation not found
    """
    annotations = gc.get(f'annotation', parameters={'itemId': item_id.strip()})
    for annotation in annotations:
        if annotation['annotation']['name'].strip().lower() == annotation_name.lower():
            return annotation['_id']
    raise ValueError(f"Annotation with name '{annotation_name}' not found for item ID {item_id}.")


def get_annotation_elements(gc, annotation_id):
    """
    Get annotation elements from an annotation ID.
    
    Args:
        gc: Girder client
        annotation_id: ID of the annotation
        
    Returns:
        list: List of annotation elements
        
    Raises:
        ValueError: If elements not found
    """
    annotation = gc.get(f'annotation/{annotation_id}')
    if 'elements' in annotation['annotation']:
        return annotation['annotation']['elements']
    else:
        raise ValueError(f"'elements' key not found in annotation with ID {annotation_id}")


def process_point_annotation_elements(elements):
    """
    Process point annotation elements.
    
    Args:
        elements: List of annotation elements
        
    Returns:
        list: List of Point objects
    """
    points = []
    for element in elements:
        if element['type'] == 'point':
            points.append(Point(element['center'][:2]))
    return points


def process_annotation_elements(elements):
    """
    Process polygon annotation elements.
    
    Args:
        elements: List of annotation elements
        
    Returns:
        dict: Dictionary mapping labels to list of polygons
    """
    labels = {}
    for element in elements:
        label = element.get('label', {}).get('value', "unknown")
        if label is not None and label != "":
            if label not in labels:
                labels[label] = []
            labels[label].append(np.array(element['points'])[:, :2])
    
    return labels


def find_closest_artery_to_point(point, artery_polygons):
    """
    Find the closest artery polygon to a given point.
    
    First checks if point is inside any polygon. If not, finds the nearest polygon.
    
    Args:
        point: Shapely Point object
        artery_polygons: List of Polygon objects or coordinate arrays
        
    Returns:
        numpy.ndarray: Coordinates of the closest artery polygon
    """
    closest_artery = None
    min_distance = float('inf')
    
    for artery_poly in artery_polygons:
        artery_polygon = Polygon(artery_poly)
        
        if artery_polygon.contains(point):
            return artery_poly
        
        distance = point.distance(artery_polygon)
        if distance < min_distance:
            min_distance = distance
            closest_artery = artery_poly
            
    return closest_artery


def save_cropped_artery_image(svs_file_path, artery_poly, output_cropped_path, save_flag, margin=10):
    """
    Crop and save artery region from WSI.
    
    Args:
        svs_file_path: Path to WSI file
        artery_poly: Polygon coordinates as numpy array
        output_cropped_path: Path to save cropped image
        save_flag: Whether to save the image
        margin: Margin in pixels to add around artery
        
    Returns:
        tuple: (xmin, ymin, xmax, ymax) bounding box coordinates
    """
    artery_polygon = Polygon(artery_poly)
    slide = tiffslide.TiffSlide(svs_file_path)
    slide_dims = slide.level_dimensions[0]
    
    x_min, y_min, x_max, y_max = artery_polygon.bounds
    
    # Add margin and clamp to slide dimensions
    x_min = max(0, int(x_min) - margin)
    y_min = max(0, int(y_min) - margin)
    x_max = min(slide_dims[0], int(x_max) + margin)
    y_max = min(slide_dims[1], int(y_max) + margin)
    
    # Read region
    region = slide.read_region((x_min, y_min), 0, (x_max - x_min, y_max - y_min))
    region_np = np.array(region.convert("RGB"))
    
    # Save if requested
    if save_flag:
        cv2.imwrite(output_cropped_path, cv2.cvtColor(region_np, cv2.COLOR_RGB2BGR))
    
    return x_min, y_min, x_max, y_max