# Has file download and validation utilities for Hyalinosis Segmentation and also functions to
# validate annotations and download required files from first-party storage.

import logging
from typing import List
from hyalseg.config import DEFAULT_ANNOTATIONS_REQ
from hyalseg.utils import get_local_file_path

logger = logging.getLogger(__name__)

def check_annotations(annotation_list: List[str], annotations: list) -> bool:
    """
    Check whether all required annotations are present.
    Args:
        annotation_list: List of required annotation names
        annotations: this item's annotations, from storage_client.get_annotations()
    Returns:
        bool: True if all annotations present, False otherwise
    """
    if not annotation_list:
        raise ValueError("Please provide at least one annotation file to verify")

    names = [annotation['annotation']['name'].strip().lower() for annotation in annotations]

    for annotationName in annotation_list:
        if annotationName.lower() not in names:
            logger.warning(f"Annotation '{annotationName}' is not present on the slide. Please upload it and try again")
            return False
    return True

def check_and_download_files(item_id: str, client, annotations: list, annotation_list: List[str] = None) -> str:
    """
    Check for required annotations and download the WSI file.
    Args:
        item_id: Item ID of the WSI
        client: storage_client.StorageClient
        annotations: this item's annotations, from storage_client.get_annotations()
        annotation_list: List of required annotation names (optional)
    Returns:
        str: Local path to downloaded WSI file
    """
    if not annotation_list:
        annotation_list = DEFAULT_ANNOTATIONS_REQ

    if not check_annotations(annotation_list=annotation_list, annotations=annotations):
        raise Exception(f"Missing the annotations required for the plugin: {annotation_list}")

    local_path = get_local_file_path()
    return client.download_input(item_id, local_path)
