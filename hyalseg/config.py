"""
Configuration file for Hyalinosis Segmentation Plugin
Contains annotation names, file paths, and constants used throughout the plugin.
"""

# ============================================================================
# ANNOTATION NAMES
# ============================================================================
# Point annotations marking arteries for hyalinosis analysis
POINT_ANNOTATION_NAME = 'Hyalinosis_Point' 
# Polygon annotations for artery boundaries
ARTERY_POLYGON_ANNOTATION_NAME = 'arteries/arterioles'  
DEFAULT_ANNOTATIONS_REQ = [POINT_ANNOTATION_NAME, ARTERY_POLYGON_ANNOTATION_NAME]

# ============================================================================
# DOCKER/SYSTEM PATHS
# ============================================================================
DEFAULT_DOCKER_TMP_PATH = '/mnt/girder_worker'
TMPDIR_ENV_NAME = 'TMPDIR'

# ============================================================================
# FILE NAMES
# ============================================================================
BBOX_INFO_FILE = 'box_coordinates.csv'
RESULT_XLSX_FILENAME = 'hyalinosis_pipeline_results.xlsx'
PREDICTION_CONFIDENCE_FILENAME = 'prediction_confidence.csv'

# ============================================================================
# FOLDER NAMES
# ============================================================================
COLLECTION_NAME = 'HyalinosisSegmentation'
OP_FOLDER_NAME = 'outputs'
PREDICTIONS_FOLDER_NAME = 'predictions'
IMAGES_FOLDER_NAME = 'images'
OVERLAYS_FOLDER_NAME = 'overlays'

# ============================================================================
# EXCEL OUTPUT COLUMNS
# ============================================================================
HYALINOSIS_XLSX_COLNAMES = [
    'Sr No',
    'Slide Name',
    'Cropped Artery Name',
    'Predicted Artery Name',
    'Cropped Artery Index',
    'Xmin',
    'Ymin',
    'Xmax',
    'Ymax',
    'Hyalinosis Area (pixÂ²)',
    'Hyalinosis Percentage (%)',
    'Total Artery Area (pixÂ²)',
    'Artery Polygon Area (pixÂ²)',
    'Mean Hyalinosis Thickness (pix)',
    'isMaskComplete',
    'Prediction Confidence',
    'Major Axis Length',
    'Minor Axis Length',
    'Circumferential Coverage (%)'
]

# ============================================================================
# JSON ANNOTATION TEMPLATE
# ============================================================================
JSON_ANNOTATION_TEMPLATE = {
    "elements": [],
    "name": "Hyalinosis_Seg_output"
}

# ============================================================================
# MODEL SETTINGS
# ============================================================================
IMAGE_WIDTH = 800
IMAGE_HEIGHT = 800
THRESHOLD = 0.5  # Binary segmentation threshold

# ============================================================================
# CROPPING SETTINGS
# ============================================================================
DEFAULT_ARTERY_MARGIN = 50  # Default margin in pixels around arteries