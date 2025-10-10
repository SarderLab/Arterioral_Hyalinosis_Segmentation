"""
Utilities module for Arteriolar Hyalinosis Segmentation.

This module provides various utility functions for:
- Metric calculations
- Loss functions
- Visualization
- General helpers
"""

# Metrics
from .metrics import (
    calculate_dice,
    calculate_iou,
    calculate_accuracy,
    calculate_all_metrics,
)

# Loss functions
from .losses import (
    DiceLoss,
    FocalLoss,
    TverskyLoss,
    FocalTverskyLoss,
    CombinedLoss,
    get_loss_function,
)

# Visualization
from .visualization import (
    plot_training_history,
    plot_metrics_comparison,
    visualize_predictions,
)

# Helpers
from .helpers import (
    set_random_seed,
    save_checkpoint,
    load_checkpoint,
    count_parameters,
    get_device_info,
)

# Define what's available when doing "from utils import *"
__all__ = [
    # Metrics
    'calculate_dice',
    'calculate_iou',
    'calculate_accuracy',
    'calculate_all_metrics',
    
    # Losses
    'DiceLoss',
    'FocalLoss',
    'TverskyLoss',
    'FocalTverskyLoss',
    'CombinedLoss',
    'get_loss_function',
    
    # Visualization
    'plot_training_history',
    'plot_metrics_comparison',
    'visualize_predictions',
    
    # Helpers
    'set_random_seed',
    'save_checkpoint',
    'load_checkpoint',
    'count_parameters',
    'get_device_info',
]