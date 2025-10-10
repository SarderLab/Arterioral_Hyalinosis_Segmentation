"""
Annotation Extraction from Digital Slide Archive (DSA)

This module provides functions for extracting polygon annotations
from WSI files stored in DSA/Girder.
"""
import numpy as np


def get_annotation_id(gc, item_id, annotation_name):
    """
    Get annotation ID for a given annotation name.
    
    Args:
        gc: Girder client
        item_id: Item ID in DSA
        annotation_name: Name of the annotation to find
    
    Returns:
        str: Annotation ID
    
    Raises:
        ValueError: If annotation not found
    """
    annotations = gc.get('annotation', parameters={'itemId': item_id.strip()})
    
    # Handle variations in artery annotation names (with/without leading space)
    if annotation_name == "arteries/arterioles":
        possible_names = ["arteries/arterioles", " arteries/arterioles"]
        for annotation in annotations:
            if annotation['annotation']['name'] in possible_names:
                return annotation['_id']
    else:
        for annotation in annotations:
            if annotation['annotation']['name'] == annotation_name:
                return annotation['_id']
    
    raise ValueError(f"Annotation '{annotation_name}' not found for item ID {item_id}")


def get_annotation_elements(gc, annotation_id):
    """
    Get annotation elements for a given annotation ID.
    
    Args:
        gc: Girder client
        annotation_id: Annotation ID
    
    Returns:
        list: List of annotation elements
    
    Raises:
        ValueError: If 'elements' key not found
    """
    annotation = gc.get(f'annotation/{annotation_id}')
    
    if 'elements' in annotation['annotation']:
        return annotation['annotation']['elements']
    else:
        raise ValueError(f"'elements' key not found in annotation ID {annotation_id}")


def process_polygon_annotations(elements):
    """
    Process polygon annotation elements and group by label.
    
    Args:
        elements: List of annotation elements
    
    Returns:
        dict: Dictionary mapping labels to lists of polygon coordinates

    """
    labels = {}
    
    for element in elements:
        # Check if element is a polygon or polyline
        if element['type'] in ['polyline', 'polygon']:
            # Get label
            label = element.get('label', {}).get('value', "unknown")
            
            if label:
                if label not in labels:
                    labels[label] = []
                
                # Extract points (only x, y coordinates)
                points = np.array(element['points'])[:, :2]
                
                # Need at least 3 points to form a valid polygon
                if len(points) >= 3:
                    labels[label].append(points)
    
    return labels


def get_artery_polygons(gc, item_id):
    """
    Get all artery/arteriole polygons for an item.
    
    Args:
        gc: Girder client
        item_id: Item ID in DSA
    
    Returns:
        list: List of numpy arrays, each containing polygon coordinates
    """
    try:
        annotation_id = get_annotation_id(gc, item_id, "arteries/arterioles")
        elements = get_annotation_elements(gc, annotation_id)
        labels = process_polygon_annotations(elements)
        
        artery_polygons = []
        for label, polygons in labels.items():
            for poly_points in polygons:
                if len(poly_points) >= 3:
                    artery_polygons.append(poly_points)
        
        return artery_polygons
    
    except Exception as e:
        print(f"Error getting artery polygons: {e}")
        return []


def get_hyalinosis_polygons(gc, item_id):
    """
    Get all hyalinosis polygons for an item.
    
    Args:
        gc: Girder client
        item_id: Item ID in DSA
    
    Returns:
        list: List of numpy arrays, each containing polygon coordinates
    """
    try:
        annotation_id = get_annotation_id(gc, item_id, "hyalinosis")
        elements = get_annotation_elements(gc, annotation_id)
        labels = process_polygon_annotations(elements)
        
        hyalinosis_polygons = []
        for label, polygons in labels.items():
            for poly_points in polygons:
                if len(poly_points) >= 3:
                    hyalinosis_polygons.append(poly_points)
        
        return hyalinosis_polygons
    
    except Exception as e:
        print(f"Error getting hyalinosis polygons: {e}")
        return []


def check_annotation_exists(gc, item_id, item_name, annotation_reqs=["arteries/arterioles", "hyalinosis"]):
    """
    Check if an item has all required annotations.
    
    Args:
        gc: Girder client
        item_id: Item ID to check
        item_name: Item name for logging
        annotation_reqs: List of required annotation names
    
    Returns:
        bool: True if all required annotations are present
    """
    try:
        response = gc.get('annotation', parameters={'itemId': item_id})
        annotations = [annotation['annotation']['name'].strip() for annotation in response]
        
        # Check for arteries/arterioles (with possible space variation)
        artery_variations = ["arteries/arterioles", " arteries/arterioles"]
        has_artery = any(artery_var in annotations for artery_var in artery_variations)
        
        # Check for hyalinosis
        has_hyalinosis = "hyalinosis" in annotations
        
        if not has_artery:
            print(f"  ✗ {item_name}: Missing 'arteries/arterioles' annotation")
        if not has_hyalinosis:
            print(f"  ✗ {item_name}: Missing 'hyalinosis' annotation")
        
        return has_artery and has_hyalinosis
    
    except Exception as e:
        print(f"  ✗ Error checking annotations for {item_name}: {e}")
        return False


def print_annotation_summary(gc, item_id, item_name):
    """
    Print summary of annotations for an item.
    
    Args:
        gc: Girder client
        item_id: Item ID
        item_name: Item name for display
    """
    print(f"\nAnnotations for {item_name}:")
    print("-" * 60)
    
    try:
        # Get all annotations
        response = gc.get('annotation', parameters={'itemId': item_id})
        
        if not response:
            print("  No annotations found")
            return
        
        for annotation in response:
            ann_name = annotation['annotation']['name']
            ann_id = annotation['_id']
            
            # Get elements
            elements = get_annotation_elements(gc, ann_id)
            labels = process_polygon_annotations(elements)
            
            total_polygons = sum(len(polys) for polys in labels.values())
            
            print(f"  {ann_name}:")
            print(f"    Annotation ID: {ann_id}")
            print(f"    Total polygons: {total_polygons}")
            
            for label, polygons in labels.items():
                print(f"      {label}: {len(polygons)} polygons")
    
    except Exception as e:
        print(f"  Error: {e}")


if __name__ == "__main__":
    print("Annotation Extraction Module")
    print("=" * 80)
    print("\nThis module provides functions for extracting annotations from DSA.")
    print("\nMain functions:")
    print("  - get_artery_polygons(gc, item_id)")
    print("  - get_hyalinosis_polygons(gc, item_id)")
    print("  - check_annotation_exists(gc, item_id, item_name)")
    print("=" * 80)