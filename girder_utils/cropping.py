"""
Artery Cropping and Mask Creation Utilities

This module provides functions for cropping regions around arteries
and creating corresponding hyalinosis masks from WSI files.
"""
import numpy as np
import cv2
import tiffslide
from shapely.geometry import Point, Polygon
from PIL import Image, ImageDraw


def crop_artery_with_mask(svs_file_path, artery_poly, hyalinosis_polygons, 
                          output_image_path, output_mask_path, margin=50):
    """
    Crop around an artery and create corresponding hyalinosis mask.
    
    Args:
        svs_file_path: Path to WSI file
        artery_poly: Artery polygon coordinates (Nx2 array)
        hyalinosis_polygons: List of hyalinosis polygon coordinates
        output_image_path: Where to save cropped image
        output_mask_path: Where to save mask
        margin: Margin around artery polygon (pixels)
    
    Returns:
        tuple: (x_min, y_min, x_max, y_max, crop_width, crop_height)
    """
    # Create shapely polygon for bounds calculation
    artery_polygon = Polygon(artery_poly)
    
    # Open slide
    slide = tiffslide.TiffSlide(svs_file_path)
    slide_dims = slide.level_dimensions[0]
    
    # Get bounding box with margin
    x_min, y_min, x_max, y_max = artery_polygon.bounds
    x_min = max(0, int(x_min) - margin)
    y_min = max(0, int(y_min) - margin)
    x_max = min(slide_dims[0], int(x_max) + margin)
    y_max = min(slide_dims[1], int(y_max) + margin)
    
    crop_width = x_max - x_min
    crop_height = y_max - y_min
    
    # Extract cropped region
    region = slide.read_region((x_min, y_min), 0, (crop_width, crop_height))
    region_np = np.array(region.convert("RGB"))
    
    # Save cropped image
    cv2.imwrite(output_image_path, cv2.cvtColor(region_np, cv2.COLOR_RGB2BGR))
    
    # Create mask for hyalinosis polygons within this crop
    mask = create_hyalinosis_mask(hyalinosis_polygons, x_min, y_min, crop_width, crop_height)
    cv2.imwrite(output_mask_path, mask)
    
    return x_min, y_min, x_max, y_max, crop_width, crop_height


def create_hyalinosis_mask(hyalinosis_polygons, crop_x_min, crop_y_min, 
                           crop_width, crop_height):
    """
    Create binary mask for hyalinosis polygons within a crop region.
    
    Args:
        hyalinosis_polygons: List of hyalinosis polygon coordinates
        crop_x_min: Top-left X coordinate of crop in WSI
        crop_y_min: Top-left Y coordinate of crop in WSI
        crop_width: Width of crop
        crop_height: Height of crop
    
    Returns:
        numpy.ndarray: Binary mask (0 or 255)
    """
    # Create blank mask
    mask = Image.new('L', (crop_width, crop_height), 0)
    draw = ImageDraw.Draw(mask)
    
    # Create crop polygon for intersection checking
    crop_polygon = Polygon([
        (crop_x_min, crop_y_min),
        (crop_x_min + crop_width, crop_y_min),
        (crop_x_min + crop_width, crop_y_min + crop_height),
        (crop_x_min, crop_y_min + crop_height)
    ])
    
    # Process each hyalinosis polygon
    for hyalinosis_poly in hyalinosis_polygons:
        try:
            # Create shapely polygon
            hyalinosis_shapely = Polygon(hyalinosis_poly)
            
            # Check if hyalinosis polygon intersects with crop region
            if crop_polygon.intersects(hyalinosis_shapely):
                # Convert to crop-relative coordinates
                relative_points = []
                for point in hyalinosis_poly:
                    rel_x = point[0] - crop_x_min
                    rel_y = point[1] - crop_y_min
                    
                    # Ensure points are within crop bounds
                    rel_x = max(0, min(crop_width - 1, rel_x))
                    rel_y = max(0, min(crop_height - 1, rel_y))
                    relative_points.append((rel_x, rel_y))
                
                # Draw filled polygon on mask
                if len(relative_points) >= 3:
                    draw.polygon(relative_points, fill=255)
        
        except Exception as e:
            print(f"  Warning: Error processing hyalinosis polygon: {e}")
            continue
    
    return np.array(mask)


def find_arteries_with_hyalinosis(artery_polygons, hyalinosis_polygons, 
                                  min_overlap_ratio=0.05):
    """
    Find arteries that have hyalinosis overlap.
    
    Args:
        artery_polygons: List of artery polygon coordinates
        hyalinosis_polygons: List of hyalinosis polygon coordinates
        min_overlap_ratio: Minimum overlap ratio to consider (default: 0.05 = 5%)
    
    Returns:
        list: Indices of arteries that have hyalinosis overlap
    """
    arteries_with_hyalinosis = []
    
    print(f"  Checking {len(artery_polygons)} arteries for hyalinosis overlap...")
    
    for i, artery_poly in enumerate(artery_polygons):
        try:
            artery_shapely = Polygon(artery_poly)
            has_hyalinosis = False
            
            for hyalinosis_poly in hyalinosis_polygons:
                try:
                    hyalinosis_shapely = Polygon(hyalinosis_poly)
                    
                    if artery_shapely.intersects(hyalinosis_shapely):
                        intersection = artery_shapely.intersection(hyalinosis_shapely)
                        overlap_ratio = intersection.area / artery_shapely.area
                        
                        if overlap_ratio >= min_overlap_ratio:
                            arteries_with_hyalinosis.append(i)
                            has_hyalinosis = True
                            print(f"    Artery {i}: Has hyalinosis (overlap: {overlap_ratio:.2%})")
                            break  # Found sufficient overlap, move to next artery
                
                except Exception as e:
                    print(f"    Warning: Error checking intersection for artery {i}: {e}")
                    continue
            
            if not has_hyalinosis:
                print(f"    Artery {i}: No hyalinosis")
        
        except Exception as e:
            print(f"    Warning: Error processing artery {i}: {e}")
            continue
    
    return arteries_with_hyalinosis


def calculate_polygon_area(polygon_coords):
    """
    Calculate area of a polygon.
    
    Args:
        polygon_coords: Polygon coordinates (Nx2 array)
    
    Returns:
        float: Area in square pixels
    """
    try:
        polygon = Polygon(polygon_coords)
        return polygon.area
    except:
        return 0.0


def get_polygon_bounds(polygon_coords):
    """
    Get bounding box of a polygon.
    
    Args:
        polygon_coords: Polygon coordinates (Nx2 array)
    
    Returns:
        tuple: (x_min, y_min, x_max, y_max)
    """
    try:
        polygon = Polygon(polygon_coords)
        return polygon.bounds
    except:
        return (0, 0, 0, 0)


def validate_crop_region(x_min, y_min, x_max, y_max, slide_width, slide_height):
    """
    Validate that crop region is within slide bounds.
    
    Args:
        x_min, y_min, x_max, y_max: Crop bounds
        slide_width, slide_height: Slide dimensions
    
    Returns:
        bool: True if valid, False otherwise
    """
    if x_min < 0 or y_min < 0:
        return False
    if x_max > slide_width or y_max > slide_height:
        return False
    if x_max <= x_min or y_max <= y_min:
        return False
    return True


def crop_multiple_arteries(svs_file_path, artery_polygons, hyalinosis_polygons,
                           output_dir, base_name, margin=50, min_overlap=0.05):
    """
    Crop multiple arteries from a single slide.
    
    Args:
        svs_file_path: Path to WSI file
        artery_polygons: List of artery polygon coordinates
        hyalinosis_polygons: List of hyalinosis polygon coordinates
        output_dir: Directory to save crops
        base_name: Base name for output files
        margin: Margin around arteries
        min_overlap: Minimum overlap ratio for hyalinosis
    
    Returns:
        list: List of dictionaries with crop information
    """
    from pathlib import Path
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find arteries with hyalinosis
    artery_indices = find_arteries_with_hyalinosis(
        artery_polygons,
        hyalinosis_polygons,
        min_overlap
    )
    
    crops_info = []
    
    for idx in artery_indices:
        artery_poly = artery_polygons[idx]
        
        # Generate filenames
        image_name = f"{base_name}_artery{idx:03d}.png"
        mask_name = f"{base_name}_artery{idx:03d}.png"
        
        image_path = output_dir / 'images' / image_name
        mask_path = output_dir / 'masks' / mask_name
        
        image_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Crop artery and create mask
            x_min, y_min, x_max, y_max, width, height = crop_artery_with_mask(
                svs_file_path=svs_file_path,
                artery_poly=artery_poly,
                hyalinosis_polygons=hyalinosis_polygons,
                output_image_path=str(image_path),
                output_mask_path=str(mask_path),
                margin=margin
            )
            
            crops_info.append({
                'artery_index': idx,
                'image_path': str(image_path),
                'mask_path': str(mask_path),
                'bounds': (x_min, y_min, x_max, y_max),
                'size': (width, height)
            })
            
            print(f"    ✓ Created crop {idx}: {image_name}")
        
        except Exception as e:
            print(f"    ✗ Error creating crop for artery {idx}: {e}")
            continue
    
    return crops_info


if __name__ == "__main__":
    print("Artery Cropping Module")
    print("=" * 80)
    print("\nThis module provides functions for cropping arteries and creating masks.")
    print("\nMain functions:")
    print("  - crop_artery_with_mask(...)")
    print("  - create_hyalinosis_mask(...)")
    print("  - find_arteries_with_hyalinosis(...)")
    print("  - crop_multiple_arteries(...)")
    print("=" * 80)