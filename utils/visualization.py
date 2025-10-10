"""
Visualization Utilities for Hyalinosis Segmentation.

This module provides functions for creating various visualizations:
- Training history plots
- Metrics comparison
- Prediction overlays
- Model performance visualization
"""
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

# ============================================================================
# TRAINING HISTORY VISUALIZATION
# ============================================================================

def plot_training_history(history, save_path=None, title="Training History"):
    """
    Plot training and validation metrics over epochs.
    
    Args:
        history: Dictionary with keys 'train_loss', 'val_loss', 'train_dice', 'val_dice', etc.
        save_path: Optional path to save the plot
        title: Title for the plot
    """
    # Determine available metrics
    available_metrics = set()
    for key in history.keys():
        if key.startswith('train_') or key.startswith('val_'):
            metric = key.split('_', 1)[1]
            available_metrics.add(metric)
    
    available_metrics = sorted(list(available_metrics))
    n_metrics = len(available_metrics)
    
    if n_metrics == 0:
        print("No metrics found in history")
        return
    
    # Create subplots
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]
    
    epochs = range(1, len(history[f'train_{available_metrics[0]}']) + 1)
    
    # Plot each metric
    for idx, metric in enumerate(available_metrics):
        ax = axes[idx]
        
        train_key = f'train_{metric}'
        val_key = f'val_{metric}'
        
        if train_key in history:
            ax.plot(epochs, history[train_key], 'o-', label='Training', 
                   linewidth=2, markersize=4)
        
        if val_key in history:
            ax.plot(epochs, history[val_key], 's-', label='Validation',
                   linewidth=2, markersize=4)
        
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(metric.capitalize(), fontsize=11)
        ax.set_title(f'{metric.capitalize()} Curve', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Highlight best epoch for validation
        if val_key in history:
            if 'loss' in metric:
                best_epoch = np.argmin(history[val_key]) + 1
                best_value = np.min(history[val_key])
            else:
                best_epoch = np.argmax(history[val_key]) + 1
                best_value = np.max(history[val_key])
            
            ax.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
            ax.plot(best_epoch, best_value, 'r*', markersize=15, 
                   label=f'Best: {best_value:.4f}')
            ax.legend(fontsize=10)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

def plot_learning_rate(learning_rates, save_path=None):
    """
    Plot learning rate schedule over epochs.
    
    Args:
        learning_rates: List of learning rates per epoch
        save_path: Optional path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    epochs = range(1, len(learning_rates) + 1)
    ax.plot(epochs, learning_rates, 'o-', linewidth=2, markersize=4)
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Learning Rate', fontsize=11)
    ax.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

# ============================================================================
# METRICS COMPARISON
# ============================================================================

def plot_metrics_comparison(metrics_dict, save_path=None, title="Metrics Comparison"):
    """
    Create bar chart comparing metrics across different models or configurations.
    
    Args:
        metrics_dict: Dictionary mapping model names to their metrics
                     {'Model1': {'dice': 0.85, 'iou': 0.75, ...}, ...}
        save_path: Optional path to save the plot
        title: Title for the plot
    """
    # Extract metric names (assuming all models have same metrics)
    first_model = list(metrics_dict.keys())[0]
    metric_names = list(metrics_dict[first_model].keys())
    model_names = list(metrics_dict.keys())
    
    # Prepare data
    n_metrics = len(metric_names)
    n_models = len(model_names)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]
    
    # Plot each metric
    for idx, metric_name in enumerate(metric_names):
        ax = axes[idx]
        
        values = [metrics_dict[model][metric_name] for model in model_names]
        colors = plt.cm.Set3(np.linspace(0, 1, n_models))
        
        bars = ax.bar(range(n_models), values, color=colors, alpha=0.8, edgecolor='black')
        
        ax.set_ylabel(metric_name.capitalize(), fontsize=11)
        ax.set_title(metric_name.capitalize(), fontsize=12, fontweight='bold')
        ax.set_xticks(range(n_models))
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.0])
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

def plot_confusion_matrix(confusion_dict, save_path=None, title="Confusion Matrix"):
    """
    Plot confusion matrix as a heatmap.
    
    Args:
        confusion_dict: Dictionary with 'TP', 'TN', 'FP', 'FN' keys
        save_path: Optional path to save the plot
        title: Title for the plot
    """
    import matplotlib.patches as mpatches
    
    # Create confusion matrix array
    cm = np.array([
        [confusion_dict['TP'], confusion_dict['FN']],
        [confusion_dict['FP'], confusion_dict['TN']]
    ])
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot heatmap
    im = ax.imshow(cm, cmap='Blues', alpha=0.8)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Count', rotation=270, labelpad=20)
    
    # Set ticks and labels
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Positive', 'Negative'])
    ax.set_yticklabels(['Positive', 'Negative'])
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, f'{cm[i, j]:,}',
                          ha="center", va="center", color="black", fontsize=14)
    
    # Add labels
    labels = [['TP', 'FN'], ['FP', 'TN']]
    for i in range(2):
        for j in range(2):
            ax.text(j, i - 0.3, labels[i][j],
                   ha="center", va="center", color="red", fontsize=10, fontweight='bold')
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

# ============================================================================
# PREDICTION VISUALIZATION
# ============================================================================

def visualize_predictions(images, masks, predictions, save_path=None, 
                         max_samples=10, figsize_per_sample=(15, 5)):
    """
    Visualize multiple prediction samples in a grid.
    
    Args:
        images: List or array of images
        masks: List or array of ground truth masks
        predictions: List or array of predictions
        save_path: Optional path to save the plot
        max_samples: Maximum number of samples to visualize
        figsize_per_sample: Figure size per sample
    """
    n_samples = min(len(images), max_samples)
    
    fig, axes = plt.subplots(n_samples, 3, figsize=(figsize_per_sample[0], 
                                                     figsize_per_sample[1] * n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(n_samples):
        # Get data
        image = images[idx]
        mask = masks[idx]
        pred = predictions[idx]
        
        # Convert to numpy if needed
        if hasattr(image, 'cpu'):
            image = image.cpu().numpy()
        if hasattr(mask, 'cpu'):
            mask = mask.cpu().numpy()
        if hasattr(pred, 'cpu'):
            pred = pred.cpu().numpy()
        
        # Handle channel dimension
        if image.ndim == 3 and image.shape[0] == 3:
            image = np.transpose(image, (1, 2, 0))
        
        if mask.ndim == 3:
            mask = mask.squeeze()
        if pred.ndim == 3:
            pred = pred.squeeze()
        
        # Plot image
        axes[idx, 0].imshow(image)
        axes[idx, 0].set_title('Image', fontsize=10)
        axes[idx, 0].axis('off')
        
        # Plot ground truth
        axes[idx, 1].imshow(mask, cmap='gray')
        axes[idx, 1].set_title('Ground Truth', fontsize=10)
        axes[idx, 1].axis('off')
        
        # Plot prediction
        axes[idx, 2].imshow(pred, cmap='gray')
        axes[idx, 2].set_title('Prediction', fontsize=10)
        axes[idx, 2].axis('off')
    
    plt.suptitle('Prediction Samples', fontsize=14, fontweight='bold', y=1.0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

def create_prediction_overlay(image, mask, prediction, alpha=0.4):
    """
    Create overlay visualization with colored masks.
    
    Args:
        image: Input image (H, W, 3) or (3, H, W)
        mask: Ground truth mask (H, W)
        prediction: Predicted mask (H, W)
        alpha: Transparency level
    
    Returns:
        numpy.ndarray: Overlay image
    """
    # Convert to numpy if needed
    if hasattr(image, 'cpu'):
        image = image.cpu().numpy()
    if hasattr(mask, 'cpu'):
        mask = mask.cpu().numpy()
    if hasattr(prediction, 'cpu'):
        prediction = prediction.cpu().numpy()
    
    # Handle channel dimension
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    
    # Normalize image
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    
    # Ensure RGB
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Squeeze masks
    if mask.ndim > 2:
        mask = mask.squeeze()
    if prediction.ndim > 2:
        prediction = prediction.squeeze()
    
    # Create overlay
    overlay = image.copy().astype(np.float32)
    
    # Colors (BGR format)
    GT_COLOR = np.array([20, 255, 57])      # Neon green
    PRED_COLOR = np.array([255, 255, 77])   # Neon light blue
    
    # Apply colors
    mask_binary = (mask > 0.5).astype(np.uint8)
    pred_binary = (prediction > 0.5).astype(np.uint8)
    
    overlay[mask_binary == 1] = GT_COLOR
    overlay[pred_binary == 1] = PRED_COLOR
    
    # Blend with original image
    result = cv2.addWeighted(image.astype(np.float32), 1 - alpha, overlay, alpha, 0)
    result = result.astype(np.uint8)
    
    return result

# ============================================================================
# DISTRIBUTION PLOTS
# ============================================================================

def plot_metric_distribution(metric_values, metric_name='Dice', save_path=None):
    """
    Plot distribution of metric values across dataset.
    
    Args:
        metric_values: List or array of metric values
        metric_name: Name of the metric
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    axes[0].hist(metric_values, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0].axvline(np.mean(metric_values), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(metric_values):.4f}')
    axes[0].axvline(np.median(metric_values), color='green', linestyle='--',
                   linewidth=2, label=f'Median: {np.median(metric_values):.4f}')
    axes[0].set_xlabel(metric_name, fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title(f'{metric_name} Distribution', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot(metric_values, vert=True)
    axes[1].set_ylabel(metric_name, fontsize=11)
    axes[1].set_title(f'{metric_name} Box Plot', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Add statistics text
    stats_text = f'Mean: {np.mean(metric_values):.4f}\n'
    stats_text += f'Std: {np.std(metric_values):.4f}\n'
    stats_text += f'Min: {np.min(metric_values):.4f}\n'
    stats_text += f'Max: {np.max(metric_values):.4f}'
    axes[1].text(1.15, 0.5, stats_text, transform=axes[1].transAxes,
                fontsize=10, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Visualization Utilities Module")
    print("=" * 80)
    
    # Test training history plot
    print("\nTesting training history plot...")
    history = {
        'train_loss': np.random.rand(50) + 0.5,
        'val_loss': np.random.rand(50) + 0.6,
        'train_dice': 0.5 + np.random.rand(50) * 0.3,
        'val_dice': 0.5 + np.random.rand(50) * 0.3,
    }
    plot_training_history(history, title="Test Training History")
    
    # Test metrics comparison
    print("\nTesting metrics comparison...")
    metrics = {
        'Model A': {'dice': 0.85, 'iou': 0.75, 'accuracy': 0.95},
        'Model B': {'dice': 0.87, 'iou': 0.77, 'accuracy': 0.96},
        'Model C': {'dice': 0.83, 'iou': 0.73, 'accuracy': 0.94}
    }
    plot_metrics_comparison(metrics, title="Test Metrics Comparison")
    
    print("\n✓ All visualization tests completed!")