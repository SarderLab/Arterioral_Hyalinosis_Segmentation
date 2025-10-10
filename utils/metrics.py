"""
Metrics for Segmentation Evaluation.

This module provides functions to calculate various segmentation metrics:
- Dice coefficient
- IoU (Jaccard index)
- Accuracy, Precision, Recall
- Sensitivity, Specificity
- F1 score
"""
import numpy as np
import torch

# ============================================================================
# CORE METRICS
# ============================================================================

def calculate_dice(y_true, y_pred, epsilon=1e-7):
    """
    Calculate Dice coefficient (F1 score for binary segmentation).
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
        epsilon: Small constant for numerical stability
    
    Returns:
        float: Dice coefficient [0, 1]
    
    Formula:
        Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    """
    # Handle both torch tensors and numpy arrays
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
    """
    Calculate IoU (Intersection over Union / Jaccard index).
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
        epsilon: Small constant for numerical stability
    
    Returns:
        float: IoU score [0, 1]
    
    Formula:
        IoU = |X ∩ Y| / |X ∪ Y|
    """
    # Handle both torch tensors and numpy arrays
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
    """
    Calculate pixel-wise accuracy.
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
    
    Returns:
        float: Accuracy [0, 1]
    """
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
    """
    Calculate precision (positive predictive value).
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
        epsilon: Small constant for numerical stability
    
    Returns:
        float: Precision [0, 1]
    
    Formula:
        Precision = TP / (TP + FP)
    """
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
    """
    Calculate recall (sensitivity, true positive rate).
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
        epsilon: Small constant for numerical stability
    
    Returns:
        float: Recall [0, 1]
    
    Formula:
        Recall = TP / (TP + FN)
    """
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
    """
    Calculate specificity (true negative rate).
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
        epsilon: Small constant for numerical stability
    
    Returns:
        float: Specificity [0, 1]
    
    Formula:
        Specificity = TN / (TN + FP)
    """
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

def calculate_f1(y_true, y_pred, epsilon=1e-7):
    """
    Calculate F1 score (harmonic mean of precision and recall).
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
        epsilon: Small constant for numerical stability
    
    Returns:
        float: F1 score [0, 1]
    
    Formula:
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """
    precision = calculate_precision(y_true, y_pred, epsilon)
    recall = calculate_recall(y_true, y_pred, epsilon)
    
    return (2 * precision * recall + epsilon) / (precision + recall + epsilon)

# ============================================================================
# CONFUSION MATRIX
# ============================================================================

def calculate_confusion_matrix(y_true, y_pred):
    """
    Calculate confusion matrix elements.
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
    
    Returns:
        dict: Dictionary with TP, TN, FP, FN counts
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.view(-1).long()
        y_pred = y_pred.view(-1).long()
        tp = torch.sum((y_pred == 1) & (y_true == 1)).item()
        tn = torch.sum((y_pred == 0) & (y_true == 0)).item()
        fp = torch.sum((y_pred == 1) & (y_true == 0)).item()
        fn = torch.sum((y_pred == 0) & (y_true == 1)).item()
    else:
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        tp = np.sum((y_pred == 1) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
    
    return {
        'TP': tp,
        'TN': tn,
        'FP': fp,
        'FN': fn
    }

# ============================================================================
# COMBINED METRICS
# ============================================================================

def calculate_all_metrics(y_true, y_pred, epsilon=1e-7):
    """
    Calculate all segmentation metrics at once.
    
    Args:
        y_true: Ground truth masks (binary)
        y_pred: Predicted masks (binary)
        epsilon: Small constant for numerical stability
    
    Returns:
        dict: Dictionary containing all metrics
    """
    metrics = {
        'accuracy': calculate_accuracy(y_true, y_pred),
        'precision': calculate_precision(y_true, y_pred, epsilon),
        'recall': calculate_recall(y_true, y_pred, epsilon),
        'specificity': calculate_specificity(y_true, y_pred, epsilon),
        'sensitivity': calculate_recall(y_true, y_pred, epsilon),  # Same as recall
        'dice': calculate_dice(y_true, y_pred, epsilon),
        'iou': calculate_iou(y_true, y_pred, epsilon),
        'f1': calculate_f1(y_true, y_pred, epsilon),
    }
    
    # Add confusion matrix
    confusion = calculate_confusion_matrix(y_true, y_pred)
    metrics.update(confusion)
    
    return metrics

# ============================================================================
# BATCH METRICS
# ============================================================================

def calculate_batch_metrics(y_true_batch, y_pred_batch, epsilon=1e-7):
    """
    Calculate metrics for a batch of images.
    
    Args:
        y_true_batch: Batch of ground truth masks [B, 1, H, W]
        y_pred_batch: Batch of predicted masks [B, 1, H, W]
        epsilon: Small constant for numerical stability
    
    Returns:
        dict: Average metrics across the batch
    """
    batch_size = y_true_batch.shape[0]
    
    # Initialize metric sums
    metrics_sum = {
        'accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'specificity': 0.0,
        'dice': 0.0,
        'iou': 0.0,
        'f1': 0.0,
    }
    
    # Calculate metrics for each sample
    for i in range(batch_size):
        sample_metrics = calculate_all_metrics(
            y_true_batch[i],
            y_pred_batch[i],
            epsilon
        )
        
        for key in metrics_sum:
            metrics_sum[key] += sample_metrics[key]
    
    # Calculate averages
    metrics_avg = {key: value / batch_size for key, value in metrics_sum.items()}
    
    return metrics_avg

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def print_metrics(metrics, title="Metrics"):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
        title: Title to display
    """
    print("\n" + "=" * 60)
    print(f"{title}")
    print("=" * 60)
    
    metric_order = ['accuracy', 'precision', 'recall', 'specificity', 
                   'sensitivity', 'dice', 'iou', 'f1']
    
    for metric_name in metric_order:
        if metric_name in metrics:
            value = metrics[metric_name]
            print(f"{metric_name.capitalize():15s}: {value:.4f}")
    
    # Print confusion matrix if available
    if 'TP' in metrics:
        print("\nConfusion Matrix:")
        print(f"  TP: {metrics['TP']:10d}  |  FN: {metrics['FN']:10d}")
        print(f"  FP: {metrics['FP']:10d}  |  TN: {metrics['TN']:10d}")
    
    print("=" * 60)


def compare_metrics(metrics1, metrics2, name1="Model 1", name2="Model 2"):
    """
    Compare metrics from two models.
    
    Args:
        metrics1: Metrics dictionary from first model
        metrics2: Metrics dictionary from second model
        name1: Name of first model
        name2: Name of second model
    """
    print("\n" + "=" * 80)
    print(f"METRICS COMPARISON: {name1} vs {name2}")
    print("=" * 80)
    
    metric_order = ['accuracy', 'precision', 'recall', 'specificity', 
                   'dice', 'iou', 'f1']
    
    print(f"\n{'Metric':<15s} | {name1:<12s} | {name2:<12s} | {'Difference':<12s}")
    print("-" * 80)
    
    for metric_name in metric_order:
        if metric_name in metrics1 and metric_name in metrics2:
            val1 = metrics1[metric_name]
            val2 = metrics2[metric_name]
            diff = val2 - val1
            diff_str = f"{diff:+.4f}"
            
            print(f"{metric_name.capitalize():<15s} | {val1:>12.4f} | {val2:>12.4f} | {diff_str:>12s}")
    
    print("=" * 80)

def save_metrics_to_csv(metrics_dict, save_path):
    """
    Save metrics dictionary to CSV file.
    
    Args:
        metrics_dict: Dictionary of metrics (can be nested)
        save_path: Path to save CSV file
    """
    import pandas as pd
    
    # Flatten nested dictionary if needed
    flat_metrics = {}
    for key, value in metrics_dict.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat_metrics[f"{key}_{sub_key}"] = sub_value
        else:
            flat_metrics[key] = value
    
    # Create DataFrame and save
    df = pd.DataFrame([flat_metrics])
    df.to_csv(save_path, index=False)
    print(f"✓ Metrics saved to: {save_path}")

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Segmentation Metrics Module")
    print("=" * 80)
    
    # Create dummy data
    y_true = torch.randint(0, 2, (1, 1, 100, 100)).float()
    y_pred = torch.randint(0, 2, (1, 1, 100, 100)).float()
    
    # Calculate all metrics
    print("\nCalculating metrics on dummy data...")
    metrics = calculate_all_metrics(y_true, y_pred)
    
    # Print results
    print_metrics(metrics, "Test Metrics")
    
    # Test batch metrics
    print("\nTesting batch metrics...")
    y_true_batch = torch.randint(0, 2, (4, 1, 100, 100)).float()
    y_pred_batch = torch.randint(0, 2, (4, 1, 100, 100)).float()
    batch_metrics = calculate_batch_metrics(y_true_batch, y_pred_batch)
    print_metrics(batch_metrics, "Batch Average Metrics")
    
    print("\n✓ All tests completed successfully!")