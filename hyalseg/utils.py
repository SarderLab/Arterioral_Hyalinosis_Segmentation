"""
Girder/DSA utility functions for Hyalinosis Segmentation Plugin

Handles file operations, annotation uploads, and DSA API interactions.
"""

import os
import copy
import json
import logging
from hyalseg.config import (
    DEFAULT_DOCKER_TMP_PATH,
    IMAGES_FOLDER_NAME, 
    TMPDIR_ENV_NAME, 
    COLLECTION_NAME,
    OP_FOLDER_NAME,
    JSON_ANNOTATION_TEMPLATE, 
    PREDICTIONS_FOLDER_NAME,
    OVERLAYS_FOLDER_NAME
)
from girder_client import GirderClient

logger = logging.getLogger(__name__)

def get_local_file_path():
    """
    Get the local temporary file path for processing.
    
    Tries to access Docker mount location or DSA's temp file location.
    
    Returns:
        str: Path to temporary directory
        
    Raises:
        Exception: If temporary folder filepath cannot be determined
    """
    filepath = ''
    
    # Try to access mnt location (specific to Docker DSA deployment at UF)
    if os.path.exists(DEFAULT_DOCKER_TMP_PATH):
        filepath = '{}/{}'.format(DEFAULT_DOCKER_TMP_PATH, os.listdir(DEFAULT_DOCKER_TMP_PATH)[0])
    # DSA's tmp file location is specified with this env value
    elif os.getenv(TMPDIR_ENV_NAME, None):
        filepath = os.getenv(TMPDIR_ENV_NAME)
    else:
        raise Exception("Please set the temporary folder filepath ENV variable")
    
    return filepath

def getItemId(gc: GirderClient, file_id: str) -> str:
    """
    Get the corresponding itemId for a fileId on Girder.
    
    Args:
        gc (GirderClient): Authenticated girder-client object
        file_id (str): The file_id of the file
        
    Returns:
        str: ItemId of the given file
        
    Raises:
        ValueError: If gc or file_id is invalid
        Exception: If API call fails
    """
    if not gc:
        raise ValueError("Please pass the gc object to access girder API")
    
    if not file_id:
        raise ValueError("File ID cannot be empty")
    
    try:
        response = gc.get(f'/file/{file_id}')
        return response['itemId']
    except Exception as e:
        raise e

def get_file_name(gc: GirderClient, fileid: str) -> str:
    """
    Return the filename for a given fileid.
    
    Args:
        gc (GirderClient): The girderClient object for interacting with Girder API
        fileid (str): The file id of the file for which name is requested
        
    Returns:
        str: Filename on Girder for the requested fileid
        
    Raises:
        ValueError: If fileid is empty or file name is empty
        Exception: If API call fails
    """
    try:
        if not fileid:
            raise ValueError("FileId cannot be empty")
        
        response = gc.get(f'/file/{fileid}')
        
        if not response.get('name'):
            raise ValueError("File Name is empty string")
        
        return response.get('name')
    except Exception as e:
        raise e

def getFiles(gc: GirderClient, itemId: str) -> list:
    """
    Return all files present in the files section of an item on Girder.
    
    Args:
        gc (GirderClient): The girderClient object for interacting with Girder API
        itemId (str): The itemId of the item for which this information is requested
        
    Returns:
        list[dict]: List of JSON objects with complete information about each file
        
    Raises:
        ValueError: If itemId or gc is invalid
        Exception: If API call fails
    """
    endpoint = f'/item/{itemId}/files'
    
    try:
        if not itemId or not gc:
            raise ValueError("Please pass the ItemId and the girder client object")

        # limit=0 tells Girder to return all results, unbounded by its default page size.
        response = gc.get(endpoint, parameters={'limit': 0})
        return response
    except Exception as e:
        raise e

def get_folderId(gc: GirderClient, collectionName: str = None) -> str:
    """
    Retrieve the folderId where output PNGs will be stored.
    
    By default, looks for a collection with name from config. If it doesn't exist,
    creates it. Then checks for an 'outputs' folder and creates if absent.
    
    Args:
        gc (GirderClient): The Girder Client object to interact with the Girder API
        collectionName (str, optional): Collection name for output masks. Defaults to None.
        
    Returns:
        str: FolderId where resulting masks will be stored
        
    Raises:
        ValueError: If gc is invalid
        Exception: If collection or folder cannot be created
    """
    if not gc:
        raise ValueError("Please pass the girder client object")
    
    if not collectionName:
        collectionName = COLLECTION_NAME
    
    try:
        collectionEndpoint = f'/collection?text={collectionName}'
        collection = gc.get(collectionEndpoint)
        
        if not collection:
            collection = gc.createCollection(collectionName, public=True)
        
        if isinstance(collection, list):
            collectionId = collection[0]['_id']
        else:
            collectionId = collection["_id"]
        
        if not collectionId:
            raise Exception(f"Unable to create Collection {collectionName}")
        
        folder = gc.get(path='folder', parameters={
            "parentType": "collection",
            "parentId": collectionId,
            "name": OP_FOLDER_NAME
        })
        
        if not folder:
            folder = gc.createFolder(
                parentId=collectionId,
                parentType='collection', 
                name=OP_FOLDER_NAME, 
                public=True
            )
        
        if isinstance(folder, list):
            return folder[0]["_id"]
        
        return folder["_id"]
    
    except Exception as e:
        raise e

def generateAnnotationJSON(girder_items: list, box_coords_dict: dict) -> dict:
    """
    Generate annotation data for displaying hyalinosis segmentation results.
    
    Args:
        girder_items (list): List of (imagename, girderId) tuples
        box_coords_dict (dict): Original dimensions of result images
        
    Returns:
        dict: Annotation JSON for DSA
    """
    json_data = copy.deepcopy(JSON_ANNOTATION_TEMPLATE)
    elements = []
    
    for image, itemId in girder_items:
        annotation_item = {
            "type": "image",
            "opacity": 0.5,
            "hasAlpha": False
        }
        
        bbox = box_coords_dict.get(image)
        if not bbox:
            continue
        
        width = bbox["xmin"]
        height = bbox["ymin"]
        
        annotation_item["girderId"] = itemId
        annotation_item["transform"] = {
            "xoffset": width,
            "yoffset": height
        }
        
        elements.append(annotation_item)
    
    json_data["elements"] = elements
    return json_data

def uploadHyalinosisAnnotations(gc: GirderClient, item_id: str, dataset_path: str, box_coords_dict: dict, upload_folder: str = "predictions") -> None:
    """
    Upload hyalinosis segmentation results to DSA.
    
    Uploads masks to item files, creates annotation layer with image overlays,
    and uploads large-image format versions.
    
    Args:
        gc (GirderClient): Girder client object
        item_id (str): ItemID of the SVS image on Girder
        dataset_path (str): Base path for accessing local result files
        box_coords_dict (dict): Dictionary with original dimensions of masks
        upload_folder (str): Folder to upload from ('predictions' or 'overlays')
    Raises:
        ValueError: If dataset_path is invalid
        Exception: If upload fails
    """
    if not dataset_path:
        raise ValueError("Please pass the dataset path")
    
    # pred_path = os.path.join(dataset_path, PREDICTIONS_FOLDER_NAME)
    folder_name = OVERLAYS_FOLDER_NAME if upload_folder == 'overlays' else PREDICTIONS_FOLDER_NAME
    folder_path = os.path.join(dataset_path, folder_name)
    images = [item for item in os.listdir(folder_path) if item.endswith('.webp')]

    cropped_img_path = os.path.join(dataset_path, IMAGES_FOLDER_NAME)
    cropped_images = [item for item in os.listdir(cropped_img_path) if item.endswith('.webp')]

    girder_items = []

    logger.info(f"Uploading {len(cropped_images)} cropped source image(s) to item {item_id}")
    for idx, image in enumerate(cropped_images):
        image_path = f"{cropped_img_path}/{image}"
        file_name = f"{image.split('_cropped')[0]}_cropped_artery_image.webp"
        logger.info(f"[{idx + 1}/{len(cropped_images)}] Uploading '{image_path}' to Girder as '{file_name}'")
        uploadImages(gc,item_id,file_path=image_path,filename=file_name)


    logger.info(f"Uploading {len(images)} {folder_name} image(s) to item {item_id}")
    for image in images:
        image_path = f"{folder_path}/{image}"
        # folderId = get_folderId(gc=gc)

        # Name to pair with the uploaded crop (`..._cropped_artery_image.webp`)
        # via simple suffix substitution on the consumer side.
        predicted_file_name = f"{image.split('_cropped')[0]}_predicted_artery_image.webp"

        # Upload copy to item files section for dependent plugins
        uploadImages(gc,item_id,file_path=image_path,filename=predicted_file_name)

        # Upload another copy for annotation generation
        # try:
            # output = gc.uploadFileToFolder(folderId=folderId, filepath=image_path)
            # itemId = output.get('itemId')

            # Drop any stale large-image tiles left over from a previous run of
            # this pipeline on the same item, otherwise the tiles POST below
            # fails with "Item already has largeImage set."
            # try:
            #     gc.delete(f'/item/{itemId}/tiles')
            # except Exception:
            #     pass

            # Convert PNGs to large-image format for compatibility
        #     gc.post(f'/item/{itemId}/tiles')
        #     girder_items.append((image, itemId))
        #     logger.info(f"Converted '{image}' (item {itemId}) to large-image tiles for annotation display")
        # except Exception as e:
        #     logger.error(f"Failed to prepare annotation image '{image}': {e}", exc_info=True)
    
    # Generate and upload annotation
    # json_data = generateAnnotationJSON(girder_items, box_coords_dict)
    # gc.post(path='annotation', parameters={"itemId": item_id}, data=json.dumps(json_data))


def uploadImages(gc: GirderClient, item_id:str, file_path:str,filename=None) -> None:
    try:
        if not gc or not item_id or not file_path:
            raise Exception(f"Please pass the parameters for file upload - (gc, item_id, file_path)")
        gc.uploadFileToItem(itemId=item_id, filepath=file_path, filename=filename)
    except Exception as e:
        raise e