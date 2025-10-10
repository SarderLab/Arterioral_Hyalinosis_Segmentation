"""
Girder/DSA Integration Utilities

This module provides utilities for interacting with Digital Slide Archive (DSA)
via the Girder API for:
- Downloading WSI files
- Extracting annotations
- Cropping regions of interest
- Creating training datasets from annotated slides
"""

# Annotation utilities
from .annotations import (
    get_annotation_id,
    get_annotation_elements,
    process_polygon_annotations,
    get_artery_polygons,
    get_hyalinosis_polygons,
)

# Download utilities
from .download import (
    download_svs_files,
    download_single_file,
)

# Cropping utilities
from .cropping import (
    crop_artery_with_mask,
    create_hyalinosis_mask,
    find_arteries_with_hyalinosis,
)

# Dataset creation
from .dataset_creator import (
    create_training_dataset_from_dsa,
    process_folder_annotations,
)

# Define what's available when doing "from girder_utils import *"
__all__ = [
    # Annotations
    'get_annotation_id',
    'get_annotation_elements',
    'process_polygon_annotations',
    'get_artery_polygons',
    'get_hyalinosis_polygons',
    
    # Download
    'download_svs_files',
    'download_single_file',
    
    # Cropping
    'crop_artery_with_mask',
    'create_hyalinosis_mask',
    'find_arteries_with_hyalinosis',
    
    # Dataset creation
    'create_training_dataset_from_dsa',
    'process_folder_annotations',
]