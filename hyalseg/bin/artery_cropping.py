import numpy as np
import cv2
import tiffslide
from shapely.geometry import Point, Polygon

# retire-girder-dependency: get_annotation_id + get_annotation_elements used to be two Girder
# round-trips (list all annotations, then fetch one by ID). Since storage_client.get_annotations()
# already returns each layer's elements inline, this collapses to one lookup against the
# already-fetched list the caller passes in, no second client call needed.
def get_annotation_elements_by_name(annotations, annotation_name):
    """
    Get annotation elements for a given annotation name from an already-fetched annotation list.
    Args:
        annotations: this item's annotations, from storage_client.get_annotations()
        annotation_name: Name of the annotation to find
    Returns:
        list: List of annotation elements
    """
    for annotation in annotations:
        if annotation['annotation']['name'].strip().lower() == annotation_name.strip().lower():
            elements = annotation['annotation'].get('elements')
            if elements is None:
                raise ValueError(f"'elements' key not found in annotation '{annotation_name}'")
            return elements
    raise ValueError(f"Annotation with name '{annotation_name}' not found.")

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

    x_min = max(0, int(x_min) - margin)
    y_min = max(0, int(y_min) - margin)
    x_max = min(slide_dims[0], int(x_max) + margin)
    y_max = min(slide_dims[1], int(y_max) + margin)

    region = slide.read_region((x_min, y_min), 0, (x_max - x_min, y_max - y_min))
    region_np = np.array(region.convert("RGB"))
    if save_flag:
        cv2.imwrite(output_cropped_path, cv2.cvtColor(region_np, cv2.COLOR_RGB2BGR))
    return x_min, y_min, x_max, y_max