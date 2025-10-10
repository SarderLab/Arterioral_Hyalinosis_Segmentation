"""
Evaluation module for Arteriolar Hyalinosis Segmentation.

This module provides functionality for:
- Model evaluation on test sets
- Prediction generation
- Visualization of results
- Performance metrics computation
"""

# Main evaluator class
from .evaluator import (
    ModelEvaluator,
    evaluate_model,
    load_model_checkpoint,
)

# Define what's available when doing "from evaluation import *"
__all__ = [
    'ModelEvaluator',
    'evaluate_model',
    'load_model_checkpoint',
]