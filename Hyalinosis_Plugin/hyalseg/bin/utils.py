"""
Helper utilities for Hyalinosis Segmentation

Functions for model loading, predictions, metrics, and file operations.
"""

import torch
import os
import numpy as np
import cv2
from skimage import filters
import shutil


# ============================================================================
# MODEL LOADING AND SAVING
# ============================================================================

def load_checkpoint_from_uid(model, optimizer, file_path):
    """
    Load model checkpoint from file path.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        file_path: Path to checkpoint file
        
    Returns:
        tuple: (model, optimizer, metrics)
    """
    checkpoint = torch.load(file_path, map_location=torch.device('cpu'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Model loaded from {file_path}")
    
    metrics = checkpoint.get('metrics', None)
    return model, optimizer, metrics


# ============================================================================
# PREDICTION UTILITIES
# ============================================================================

def get_pred(logits, method='basic', threshold=None):
    """
    Convert logits to binary predictions.
    
    Args:
        logits: Model output logits
        method: Thresholding method ('basic' or 'li')
        threshold: Fixed threshold (if method='basic')
        
    Returns:
        torch.Tensor: Binary predictions
    """
    if method == 'basic':
        if isinstance(logits, torch.Tensor):
            return (logits > threshold).long()
        else:
            return (logits > threshold).astype(np.int32)
    
    elif method == 'li':
        pred = []
        for logit in logits:
            # logit is already sigmoid-activated probabilities
            threshold = filters.threshold_li(logit.detach().cpu().numpy())
            pred.append((logit > threshold).long())
        return torch.stack(pred)


# ============================================================================
# METRICS CALCULATION
# ============================================================================

def calc_dice(true_y, pred_y, epsilon=1):
    """
    Calculate Dice coefficient.
    
    Args:
        true_y: Ground truth
        pred_y: Predictions
        epsilon: Smoothing factor
        
    Returns:
        float: Dice coefficient
    """
    if all([isinstance(true_y, torch.Tensor), isinstance(pred_y, torch.Tensor)]):
        true_y = true_y.contiguous().view(-1)
        pred_y = pred_y.contiguous().view(-1)
        
        intersection = torch.sum(pred_y * true_y).detach().cpu().numpy()
        union = torch.sum(pred_y + true_y).detach().cpu().numpy()
    else:
        true_y = true_y.flatten()
        pred_y = pred_y.flatten()
        
        intersection = np.sum(true_y * pred_y)
        union = np.sum(true_y) + np.sum(pred_y)
    
    return ((2 * intersection) + epsilon) / (union + epsilon)


def calculate_metrics(true_y, pred_y):
    """
    Calculate comprehensive metrics.
    
    Args:
        true_y: Ground truth
        pred_y: Predictions
        
    Returns:
        tuple: (accuracy, precision, recall, f1, jaccard)
    """
    if all([isinstance(true_y, torch.Tensor), isinstance(pred_y, torch.Tensor)]):
        true_y = true_y.view(-1).long().cpu().detach().numpy()
        pred_y = pred_y.view(-1).long().cpu().detach().numpy()
    else:
        true_y = true_y.flatten()
        pred_y = pred_y.flatten()
    
    tp, tn, fp, fn = calculate_ss(true_y, pred_y)
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) != 0 else 0
    recall = tp / (tp + fn) if (tp + fn) != 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0
    jaccard = tp / (tp + fp + fn) if (tp + fp + fn) != 0 else 0
    
    return accuracy, precision, recall, f1, jaccard


def calculate_ss(true_y, pred_y):
    """Calculate true positives, false positives, etc."""
    tp = np.sum((true_y == 1) & (pred_y == 1))
    tn = np.sum((true_y == 0) & (pred_y == 0))
    fp = np.sum((true_y == 0) & (pred_y == 1))
    fn = np.sum((true_y == 1) & (pred_y == 0))
    
    return tp, tn, fp, fn


# ============================================================================
# FILE OPERATIONS
# ============================================================================

def create_dir(path):
    """Create directory if it doesn't exist"""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def clear_dir(path, uid=None):
    """Clear directory contents"""
    if uid:
        for file in os.listdir(path):
            if uid in file:
                file_path = os.path.join(path, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                else:
                    shutil.rmtree(file_path)
    else:
        for file in os.listdir(path):
            file_path = os.path.join(path, file)
            if os.path.exists(file_path):
                if os.path.isfile(file_path):
                    os.remove(file_path)
                else:
                    shutil.rmtree(file_path)


# ============================================================================
# MEMORY UTILITIES
# ============================================================================

def get_mem_info():
    """Print CUDA memory information"""
    print(f'''
        Memory allocated: {(torch.cuda.memory_allocated() / 1e6):.3f} MBs
        Maximum Memory Allocated: {(torch.cuda.max_memory_allocated() / 1e6):.3f} MBs
        Memory Reserved: {(torch.cuda.memory_reserved() / 1e6):.3f} MBs
        Maximum Memory Reserved: {(torch.cuda.max_memory_reserved() / 1e6):.3f} MBs
    ''')