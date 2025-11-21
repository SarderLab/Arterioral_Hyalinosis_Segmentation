"""
File download and validation utilities for Hyalinosis Segmentation

Functions to validate annotations and download required files from DSA.
"""

from girder_client import GirderClient
from typing import List
from hyalseg.config import DEFAULT_ANNOTATIONS_REQ
from hyalseg.utils import get_local_file_path, get_file_name, getFiles


def check_annotations(annotation_list: List[str], gc: GirderClient, item_id: str) -> bool:
    """
    Check whether all required annotations are present.
    
    Args:
        annotation_list: List of required annotation names
        gc: Girder client object
        item_id: Item ID for the SVS file
        
    Returns:
        bool: True if all annotations present, False otherwise
        
    Raises:
        ValueError: If annotation_list is empty
    """
    if not annotation_list:
        raise ValueError("Please provide at least one annotation file to verify")
    
    annotation_endpoint = 'annotation'
    response = gc.get(annotation_endpoint, parameters={'itemId': item_id})
    annotations = [annotation['annotation']['name'].strip().lower() for annotation in response]
    
    for annotationName in annotation_list:
        if annotationName.lower() not in annotations:
            print(f'Annotation {annotationName} is not present on the slide. Please upload it and try again')
            return False
    
    return True


def check_and_download_files(item_id: str, file_id: str, gc: GirderClient, annotation_list: List[str] = None) -> str:
    """
    Check for required annotations and download WSI file.
    
    Args:
        item_id: Item ID of the WSI
        file_id: File ID of the WSI
        gc: Girder client object
        annotation_list: List of required annotation names (optional)
        
    Returns:
        str: Local path to downloaded WSI file
        
    Raises:
        Exception: If required annotations are missing
    """
    if not annotation_list:
        annotation_list = DEFAULT_ANNOTATIONS_REQ
    
    if not check_annotations(annotation_list=annotation_list, item_id=item_id, gc=gc):
        raise Exception(f"Missing the annotations required for the plugin: {annotation_list}")
    
    local_path = get_local_file_path()
    file_name = get_file_name(gc, fileid=file_id)
    full_file_path = f"{local_path}/{file_name}"
    gc.downloadFile(fileId=file_id, path=full_file_path)
    
    return full_file_path


def download_feature_files(gc: GirderClient, itemId: str, feature_fids: List = None, feature_fnames: List = None):
    """
    Download feature files associated with the item.
    
    Args:
        gc: Girder client object
        itemId: Item ID
        feature_fids: List of file IDs to download (optional)
        feature_fnames: List of filenames to download (optional)
    """
    if not feature_fids and not feature_fnames:
        return
    
    if not feature_fids:
        feature_fids = []
    
    if not feature_fnames:
        feature_fnames = []
    
    files = getFiles(itemId=itemId, gc=gc)
    local_path = get_local_file_path()
    
    def check_if_exists(filename: str) -> str:
        """Check if file exists and return its ID"""
        for file in files:
            if file['name'].strip() == filename:
                return file['_id']
        return None
    
    # Add file IDs from filenames
    for feature_file_name in feature_fnames:
        fid = check_if_exists(feature_file_name)
        if fid:
            feature_fids.append(fid)
    
    # Download all files
    for id in feature_fids:
        path = f"{local_path}/{get_file_name(gc, id)}"
        gc.downloadFile(id, path=path)