"""
Central Configuration File for Arteriolar Hyalinosis Segmentation Project
All paths, hyperparameters, and settings are defined here for easy management.
"""
import os
from pathlib import Path

# ============================================================================
# DIRECTORY PATHS
# ============================================================================
BASE_DIR = Path('/orange/pinaki.sarder/durgasrit.dongla/Arteriolar_Hyalinosis_Segmentation')

# Input data directories
DATA_DIR = BASE_DIR / 'DN_R01' / 'data'  # Raw data (images/masks)
DATASET_DIR = BASE_DIR / 'dataset'        # Processed dataset (train/val/test splits)
WSI_DIR = BASE_DIR / 'WSI'                # Whole slide images

# Output directories
CHECKPOINT_DIR = BASE_DIR / 'checkpoints'      # Model checkpoints
RESULTS_DIR = BASE_DIR / 'results'             # Evaluation results (CSV files)
PREDICTIONS_DIR = BASE_DIR / 'predictions'     # Predicted masks
FILES_DIR = BASE_DIR / 'files'                 # Training logs and plots
LOGS_DIR = BASE_DIR / 'logs'                   # SLURM logs
VISUALIZATIONS_DIR = BASE_DIR / 'visualizations'  # Visualization overlays
PUBLIC_DIR = BASE_DIR / 'public'               # Temporary files

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
# Primary model: EfficientNet-B2 U-Net
PRIMARY_MODEL = 'efficientnet_b2_unet'

# Model variants
MODEL_VARIANTS = {
    'full': 'EfficientNetB2UNetAttention',   # Full model with all attention gates
    'light': 'EfficientNetB2UNetLight'       # Lighter model with fewer attention gates (not used for training)
}

# Alternative models (kept for comparison)
ALTERNATIVE_MODELS = {
    'unet': 'UNET',                          # Basic U-Net
    'unet_attention': 'UNETWithAttention'    # U-Net with attention gates
}

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================
# Batch and learning settings
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
NUM_EPOCHS = 100
WEIGHT_DECAY = 1e-5

# Learning rate scheduler configuration
LR_SCHEDULER = {
    'mode': 'min',          
    'factor': 0.5,          
    'patience': 8,          
    'min_lr': 1e-7,         
    'verbose': True
}

# Early stopping
EARLY_STOPPING_PATIENCE = 10  

# Cross-validation settings
K_FOLDS = 5
RANDOM_SEED = 42

# Data split ratios (for non-k-fold training)
VAL_SPLIT = 0.15   # 15% for validation
TEST_SPLIT = 0.10  # 10% for test

# ============================================================================
# DATA SETTINGS
# ============================================================================
# Image dimensions
IMAGE_WIDTH = 800
IMAGE_HEIGHT = 800

# Artery cropping parameters
ARTERY_MARGIN = 50           # Pixels to add around artery boundary
MIN_OVERLAP_RATIO = 0.05     # Minimum overlap ratio to consider hyalinosis present (5%)

# Data augmentation settings
AUGMENTATION = {
    'horizontal_flip': True,
    'coarse_dropout': True,
    'brightness_contrast': True
}

# ============================================================================
# LOSS FUNCTION CONFIGURATION
# ============================================================================
LOSS_CONFIG = {
    'type': 'combined',     # Options: 'bce', 'dice', 'combined'
    'bce_weight': 0.5,      # Weight for BCE loss in combined loss
    'dice_weight': 0.5      # Weight for Dice loss in combined loss
}

# ============================================================================
# EVALUATION SETTINGS
# ============================================================================
THRESHOLDING_METHOD = 'basic'  # Options: 'basic' (fixed threshold) or 'li' (adaptive)
THRESHOLD = 0.5                # Threshold for binary segmentation

# Metrics to compute during evaluation
METRICS = [
    'accuracy',
    'precision',
    'recall',
    'f1',
    'dice',
    'iou',
    'sensitivity',
    'specificity'
]

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================
VISUALIZATION = {
    # Colors in BGR format (OpenCV convention)
    'ground_truth_color': (20, 255, 57),   # Neon green
    'prediction_color': (255, 255, 77),    # Neon light blue
    'alpha': 0.4,                          # Transparency (0=transparent, 1=opaque)
    'contour_thickness': 2,                # Thickness of contour lines
    'num_workers': 8                       # Parallel workers for visualization generation
}

# ============================================================================
# GIRDER/DSA API SETTINGS
# ============================================================================
GIRDER_API_URL = "https://athena.rc.ufl.edu/api/v1"

# Annotation names in DSA
ANNOTATION_NAMES = {
    'arteries': ['arteries/arterioles', ' arteries/arterioles'], 
    'hyalinosis': 'hyalinosis'
}

# ============================================================================
# COMPUTE SETTINGS
# ============================================================================
NUM_WORKERS = 4        # Number of data loading workers
PIN_MEMORY = True      # Pin memory for faster GPU transfer
USE_AMP = True         # Use Automatic Mixed Precision training

# Gradient clipping
MAX_GRAD_NORM = 1.0    # Maximum gradient norm for clipping

# ============================================================================
# LOGGING SETTINGS
# ============================================================================
LOG_INTERVAL = 10      # Log every N batches during training
SAVE_BEST_ONLY = True  # Only keep best model checkpoint (by Dice score)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        CHECKPOINT_DIR, 
        RESULTS_DIR, 
        PREDICTIONS_DIR, 
        FILES_DIR, 
        LOGS_DIR, 
        VISUALIZATIONS_DIR, 
        PUBLIC_DIR,
        DATASET_DIR / 'train' / 'images',
        DATASET_DIR / 'train' / 'masks',
        DATASET_DIR / 'val' / 'images',
        DATASET_DIR / 'val' / 'masks',
        DATASET_DIR / 'test' / 'images',
        DATASET_DIR / 'test' / 'masks'
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    print("✓ All directories created successfully")


def get_model_checkpoint_dir(model_name):
    """
    Get checkpoint directory for a specific model.
    
    Args:
        model_name: Name of the model (e.g., 'EfficientNetB2UNetAttentionabc123_fold1')
    
    Returns:
        Path: Path to model's checkpoint directory
    """
    return CHECKPOINT_DIR / model_name


def get_results_path(model_name, set_type='test', epoch=None):
    """
    Get path for results CSV file.
    
    Args:
        model_name: Name of the model
        set_type: Dataset type ('train', 'val', or 'test')
        epoch: Optional epoch number
    
    Returns:
        Path: Path to results CSV file
    """
    if epoch is not None:
        filename = f"{model_name}_{set_type.lower()}_{epoch}_results.csv"
    else:
        filename = f"{model_name}_{set_type.lower()}_results.csv"
    return RESULTS_DIR / filename


def get_predictions_path(model_name, set_type='test'):
    """
    Get directory for saving prediction masks.
    
    Args:
        model_name: Name of the model
        set_type: Dataset type
    
    Returns:
        Path: Path to predictions directory
    """
    return PREDICTIONS_DIR / f"{set_type.lower()}_{model_name}"


def get_visualization_path(model_name):
    """
    Get directory for saving visualizations.
    
    Args:
        model_name: Name of the model
    
    Returns:
        Path: Path to visualizations directory
    """
    return VISUALIZATIONS_DIR / f"visualizations_{model_name}"


def print_config():
    """Print current configuration settings."""
    print("=" * 80)
    print("CONFIGURATION SETTINGS")
    print("=" * 80)
    print(f"\nPaths:")
    print(f"  Data: {DATA_DIR}")
    print(f"  Dataset: {DATASET_DIR}")
    print(f"  Checkpoints: {CHECKPOINT_DIR}")
    print(f"\nModel:")
    print(f"  Primary: {PRIMARY_MODEL}")
    print(f"  Variants: {list(MODEL_VARIANTS.keys())}")
    print(f"\nTraining:")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  K-Folds: {K_FOLDS}")
    print(f"\nData:")
    print(f"  Image Size: {IMAGE_WIDTH}x{IMAGE_HEIGHT}")
    print(f"  Artery Margin: {ARTERY_MARGIN}px")
    print(f"\nCompute:")
    print(f"  Workers: {NUM_WORKERS}")
    print(f"  Mixed Precision: {USE_AMP}")
    print("=" * 80)