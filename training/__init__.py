"""
Training module for Arteriolar Hyalinosis Segmentation.

This module contains training loops and utilities for:
- Standard training with train/val/test splits
- K-fold cross-validation training
- Model checkpointing
- Progress tracking and logging
"""

# Training functions
from .trainer import (
    train_epoch,
    validate_epoch,
    train_model,
)

# K-fold cross-validation trainer
from .kfold_trainer import (
    KFoldTrainer,
    train_single_fold,
)

# Define what's available when doing "from training import *"
__all__ = [
    # Standard training
    'train_epoch',
    'validate_epoch',
    'train_model',
    
    # K-fold training
    'KFoldTrainer',
    'train_single_fold',
]