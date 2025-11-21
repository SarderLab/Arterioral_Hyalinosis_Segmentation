"""
Metrics for Hyalinosis Segmentation Evaluation
"""

import numpy as np
import torch


def calculate_dice(y_true, y_pred, epsilon=1e-7):
    """Calculate Dice coefficient"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.contiguous().view(-1)
        y_pred = y_pred.contiguous().view(-1)
        intersection = torch.sum(y_pred * y_true).item()
        union = torch.sum(y_pred).item() + torch.sum(y_true).item()
    else:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        intersection = np.sum(y_pred * y_true)
        union = np.sum(y_pred) + np.sum(y_true)
    
    dice = (2.0 * intersection + epsilon) / (union + epsilon)
    return dice


def calculate_iou(y_true, y_pred, epsilon=1e-7):
    """Calculate IoU (Intersection over Union)"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.contiguous().view(-1)
        y_pred = y_pred.contiguous().view(-1)
        intersection = torch.sum(y_pred * y_true).item()
        union = torch.sum((y_pred + y_true) > 0).item()
    else:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        intersection = np.sum(y_pred * y_true)
        union = np.sum((y_pred + y_true) > 0)
    
    iou = (intersection + epsilon) / (union + epsilon)
    return iou


def calculate_accuracy(y_true, y_pred):
    """Calculate pixel-wise accuracy"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.view(-1)
        y_pred = y_pred.view(-1)
        correct = torch.sum(y_pred == y_true).item()
        total = y_true.numel()
    else:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        correct = np.sum(y_pred == y_true)
        total = y_true.size
    
    return correct / total


def calculate_precision(y_true, y_pred, epsilon=1e-7):
    """Calculate precision"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.view(-1).long()
        y_pred = y_pred.view(-1).long()
        tp = torch.sum((y_pred == 1) & (y_true == 1)).item()
        fp = torch.sum((y_pred == 1) & (y_true == 0)).item()
    else:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
    
    return (tp + epsilon) / (tp + fp + epsilon)


def calculate_recall(y_true, y_pred, epsilon=1e-7):
    """Calculate recall (sensitivity)"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.view(-1).long()
        y_pred = y_pred.view(-1).long()
        tp = torch.sum((y_pred == 1) & (y_true == 1)).item()
        fn = torch.sum((y_pred == 0) & (y_true == 1)).item()
    else:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fn = np.sum((y_pred == 0) & (y_true == 1))
    
    return (tp + epsilon) / (tp + fn + epsilon)


def calculate_specificity(y_true, y_pred, epsilon=1e-7):
    """Calculate specificity"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.view(-1).long()
        y_pred = y_pred.view(-1).long()
        tn = torch.sum((y_pred == 0) & (y_true == 0)).item()
        fp = torch.sum((y_pred == 1) & (y_true == 0)).item()
    else:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fp = np.sum((y_pred == 1) & (y_true == 0))
    
    return (tn + epsilon) / (tn + fp + epsilon)


def calculate_all_metrics(y_true, y_pred, epsilon=1e-7):
    """Calculate all segmentation metrics"""
    metrics = {
        'accuracy': calculate_accuracy(y_true, y_pred),
        'precision': calculate_precision(y_true, y_pred, epsilon),
        'recall': calculate_recall(y_true, y_pred, epsilon),
        'specificity': calculate_specificity(y_true, y_pred, epsilon),
        'dice': calculate_dice(y_true, y_pred, epsilon),
        'iou': calculate_iou(y_true, y_pred, epsilon),
    }
    
    return metrics