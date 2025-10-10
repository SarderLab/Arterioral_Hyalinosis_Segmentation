"""
K-Fold Cross-Validation Trainer for Hyalinosis Segmentation.

This module provides a trainer class for K-fold cross-validation training.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt

from .trainer import train_epoch, validate_epoch

# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

def combined_loss(logits, masks, bce_weight=0.5, dice_weight=0.5):
    """
    Combined BCE + Dice loss.
    
    Args:
        logits: Model output logits [B, 1, H, W]
        masks: Ground truth masks [B, 1, H, W]
        bce_weight: Weight for BCE loss (default: 0.5)
        dice_weight: Weight for Dice loss (default: 0.5)
    
    Returns:
        Combined loss value
    """
    # BCE loss
    bce = nn.BCEWithLogitsLoss()(logits, masks)
    
    # Dice loss
    probs = torch.sigmoid(logits)
    pred = (probs > 0.5).long()
    masks_long = masks.long()
    
    # Calculate Dice coefficient
    intersection = torch.sum(pred * masks_long)
    union = torch.sum(pred) + torch.sum(masks_long)
    dice = (2.0 * intersection + 1) / (union + 1)
    dice_loss = 1 - dice
    
    # Combined loss
    return bce_weight * bce + dice_weight * dice_loss

# ============================================================================
# SINGLE FOLD TRAINING
# ============================================================================

def train_single_fold(fold, train_indices, val_indices, dataset, model_class, 
                     device, checkpoint_dir, files_dir, batch_size, learning_rate,
                     num_epochs, patience=10, use_amp=True, num_workers=4):
    """
    Train a single fold in K-fold cross-validation.
    
    Args:
        fold: Fold number (1-indexed)
        train_indices: Training sample indices
        val_indices: Validation sample indices
        dataset: Full dataset
        model_class: Model class to instantiate
        device: Device to train on
        checkpoint_dir: Directory to save checkpoints
        files_dir: Directory to save training plots
        batch_size: Batch size
        learning_rate: Learning rate
        num_epochs: Number of epochs
        patience: Early stopping patience
        use_amp: Use automatic mixed precision
        num_workers: Number of data loading workers
    
    Returns:
        dict: Results including best_dice, best_epoch, and model_name
    """
    print(f"\n{'='*80}")
    print(f"TRAINING FOLD {fold}")
    print(f"Train samples: {len(train_indices)} | Val samples: {len(val_indices)}")
    print('='*80)
    
    # Create subset datasets
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    
    # Create data loaders
    train_loader = DataLoader(
        train_subset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_subset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers, 
        pin_memory=True
    )
    
    # Initialize model
    model = model_class(num_classes=1, pretrained=True).to(device)
    model_name = f"{model.__class__.__name__}{model.uid}_fold{fold}"
    print(f"Model: {model_name}")
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8, verbose=True, min_lr=1e-7
    )
    
    # Loss function
    loss_fn = combined_loss
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == 'cuda' else None
    
    # Training history
    history = {
        'train_loss': [],
        'train_dice': [],
        'val_loss': [],
        'val_dice': [],
    }
    
    # Best model tracking
    best_dice = 0.0
    best_epoch = 0
    patience_counter = 0
    
    # Training loop
    for epoch in range(num_epochs):
        print(f"\nFold {fold} | Epoch {epoch+1}/{num_epochs}")
        print("-" * 70)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, loss_fn, optimizer, device, scaler
        )
        
        # Validate
        val_metrics = validate_epoch(
            model, val_loader, loss_fn, device
        )
        
        # Update scheduler
        scheduler.step(val_metrics['loss'])
        
        # Store history
        history['train_loss'].append(train_metrics['loss'])
        history['train_dice'].append(train_metrics['dice'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice'])
        
        # Print metrics
        print(f"Train - Loss: {train_metrics['loss']:.4f} | "
              f"Dice: {train_metrics['dice']:.4f} | "
              f"Spec: {train_metrics['specificity']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f} | "
              f"Dice: {val_metrics['dice']:.4f} | "
              f"Spec: {val_metrics['specificity']:.4f}")
        
        # Check for improvement
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            model_dir = Path(checkpoint_dir) / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Delete old checkpoints
            for old_cp in model_dir.glob('*.pth'):
                old_cp.unlink()
            
            # Save new checkpoint
            checkpoint_path = model_dir / f"best_dice_{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': {
                    'train': train_metrics,
                    'val': val_metrics,
                    'val_dice': val_metrics['dice'],
                    'val_specificity': val_metrics['specificity'],
                    'train_specificity': train_metrics['specificity']
                }
            }, checkpoint_path)
            
            print(f"✓ Best Dice: {best_dice:.4f}")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
    
    # Plot training curves
    plot_fold_performance(history, files_dir, model_name)
    
    print(f"\nFold {fold} Complete - Best Dice: {best_dice:.4f} at epoch {best_epoch + 1}")
    
    return {
        'fold': fold,
        'best_dice': best_dice,
        'best_epoch': best_epoch,
        'model_name': model_name
    }

# ============================================================================
# K-FOLD TRAINER CLASS
# ============================================================================

class KFoldTrainer:
    """
    K-Fold Cross-Validation Trainer.
    
    This class handles the complete K-fold cross-validation training pipeline.
    
    Args:
        model_class: Model class to train (e.g., EfficientNetB2UNetAttention)
        dataset: Full dataset for training
        device: Device to train on
        k_folds: Number of folds (default: 5)
        batch_size: Batch size (default: 8)
        learning_rate: Learning rate (default: 5e-5)
        num_epochs: Number of epochs per fold (default: 100)
        checkpoint_dir: Directory to save checkpoints
        files_dir: Directory to save plots and logs
        seed: Random seed (default: 42)
        patience: Early stopping patience (default: 10)
        use_amp: Use automatic mixed precision (default: True)
        num_workers: Number of data loading workers (default: 4)
    """
    
    def __init__(self, model_class, dataset, device, k_folds=5, batch_size=8,
                 learning_rate=5e-5, num_epochs=100, checkpoint_dir=None,
                 files_dir=None, seed=42, patience=10, use_amp=True, num_workers=4):
        
        self.model_class = model_class
        self.dataset = dataset
        self.device = device
        self.k_folds = k_folds
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else Path('./checkpoints')
        self.files_dir = Path(files_dir) if files_dir else Path('./files')
        self.seed = seed
        self.patience = patience
        self.use_amp = use_amp
        self.num_workers = num_workers
        
        # Create directories
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
    
    def train(self):
        """
        Run K-fold cross-validation training.
        
        Returns:
            list: List of dictionaries containing results for each fold
        """
        print("\n" + "=" * 80)
        print(f"STARTING {self.k_folds}-FOLD CROSS-VALIDATION")
        print("=" * 80)
        print(f"Dataset size: {len(self.dataset)}")
        print(f"Batch size: {self.batch_size}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Epochs per fold: {self.num_epochs}")
        print(f"Early stopping patience: {self.patience}")
        print("=" * 80)
        
        # Initialize K-Fold
        kfold = KFold(n_splits=self.k_folds, shuffle=True, random_state=self.seed)
        
        # Results storage
        fold_results = []
        
        # Train each fold
        for fold, (train_idx, val_idx) in enumerate(kfold.split(range(len(self.dataset))), 1):
            result = train_single_fold(
                fold=fold,
                train_indices=train_idx,
                val_indices=val_idx,
                dataset=self.dataset,
                model_class=self.model_class,
                device=self.device,
                checkpoint_dir=self.checkpoint_dir,
                files_dir=self.files_dir,
                batch_size=self.batch_size,
                learning_rate=self.learning_rate,
                num_epochs=self.num_epochs,
                patience=self.patience,
                use_amp=self.use_amp,
                num_workers=self.num_workers
            )
            fold_results.append(result)
        
        return fold_results
    
    def print_summary(self, results):
        """
        Print summary of K-fold cross-validation results.
        
        Args:
            results: List of fold results from train()
        """
        print("\n" + "=" * 80)
        print("K-FOLD CROSS-VALIDATION SUMMARY")
        print("=" * 80)
        
        dice_scores = [r['best_dice'] for r in results]
        mean_dice = np.mean(dice_scores)
        std_dice = np.std(dice_scores)
        
        print(f"\nResults for each fold:")
        for result in results:
            print(f"  Fold {result['fold']}: Dice = {result['best_dice']:.4f} "
                  f"(epoch {result['best_epoch'] + 1}) | Model: {result['model_name']}")
        
        print(f"\nOverall Statistics:")
        print(f"  Mean Dice: {mean_dice:.4f} ± {std_dice:.4f}")
        print(f"  Best Fold: {max(results, key=lambda x: x['best_dice'])['fold']} "
              f"(Dice: {max(dice_scores):.4f})")
        print(f"  Worst Fold: {min(results, key=lambda x: x['best_dice'])['fold']} "
              f"(Dice: {min(dice_scores):.4f})")
        print("=" * 80)
    
    def save_summary(self, results, save_path):
        """
        Save K-fold results to CSV.
        
        Args:
            results: List of fold results from train()
            save_path: Path to save CSV file
        """
        df = pd.DataFrame(results)
        df.to_csv(save_path, index=False)
        print(f"\n✓ Summary saved to: {save_path}")

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def plot_fold_performance(history, save_dir, model_name):
    """
    Plot training curves for a single fold.
    
    Args:
        history: Dictionary with training history
        save_dir: Directory to save plot
        model_name: Name of the model (for filename)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], label='Training Loss', marker='o')
    axes[0].plot(epochs, history['val_loss'], label='Validation Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Dice plot
    axes[1].plot(epochs, history['train_dice'], label='Training Dice', marker='o')
    axes[1].plot(epochs, history['val_dice'], label='Validation Dice', marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Dice Score')
    axes[1].set_title('Dice Score Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = save_dir / f'{model_name}_training.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_kfold_summary(results, save_dir, filename='kfold_summary.png'):
    """
    Plot summary of K-fold cross-validation results.
    
    Args:
        results: List of fold results
        save_dir: Directory to save plot
        filename: Name of the output file
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    folds = [r['fold'] for r in results]
    dice_scores = [r['best_dice'] for r in results]
    epochs = [r['best_epoch'] + 1 for r in results]
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Dice scores per fold
    axes[0].bar(folds, dice_scores, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0].axhline(y=np.mean(dice_scores), color='red', linestyle='--', 
                    label=f'Mean: {np.mean(dice_scores):.4f}')
    axes[0].set_xlabel('Fold')
    axes[0].set_ylabel('Best Dice Score')
    axes[0].set_title('Dice Score per Fold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_xticks(folds)
    
    # Add value labels on bars
    for i, (fold, dice) in enumerate(zip(folds, dice_scores)):
        axes[0].text(fold, dice + 0.01, f'{dice:.4f}', 
                    ha='center', va='bottom', fontsize=9)
    
    # Epochs to convergence
    axes[1].bar(folds, epochs, alpha=0.7, color='coral', edgecolor='black')
    axes[1].axhline(y=np.mean(epochs), color='red', linestyle='--',
                   label=f'Mean: {np.mean(epochs):.1f}')
    axes[1].set_xlabel('Fold')
    axes[1].set_ylabel('Best Epoch')
    axes[1].set_title('Convergence Speed per Fold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_xticks(folds)
    
    # Add value labels on bars
    for i, (fold, epoch) in enumerate(zip(folds, epochs)):
        axes[1].text(fold, epoch + 1, f'{epoch}', 
                    ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('K-Fold Cross-Validation Summary', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / filename
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ K-fold summary plot saved to: {save_path}")

def compare_fold_results(results_list, model_names, save_dir, filename='fold_comparison.png'):
    """
    Compare K-fold results from different models or configurations.
    
    Args:
        results_list: List of K-fold results (each is a list of fold dictionaries)
        model_names: List of model names corresponding to results_list
        save_dir: Directory to save plot
        filename: Name of the output file
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Dice scores per fold for each model
    ax1 = axes[0]
    x = np.arange(len(results_list[0]))  # Number of folds
    width = 0.8 / len(results_list)
    
    for idx, (results, name) in enumerate(zip(results_list, model_names)):
        dice_scores = [r['best_dice'] for r in results]
        offset = (idx - len(results_list)/2 + 0.5) * width
        ax1.bar(x + offset, dice_scores, width, label=name, alpha=0.8)
    
    ax1.set_xlabel('Fold')
    ax1.set_ylabel('Best Dice Score')
    ax1.set_title('Dice Score Comparison Across Folds')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Fold {i+1}' for i in range(len(results_list[0]))])
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Mean dice with error bars
    ax2 = axes[1]
    means = [np.mean([r['best_dice'] for r in results]) for results in results_list]
    stds = [np.std([r['best_dice'] for r in results]) for results in results_list]
    
    x_pos = np.arange(len(model_names))
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    
    bars = ax2.bar(x_pos, means, yerr=stds, capsize=10, alpha=0.8, color=colors)
    ax2.set_ylabel('Mean Dice Score')
    ax2.set_title('Average Performance with Standard Deviation')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(model_names, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.4f}\n±{std:.4f}',
                ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Model Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / filename
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Comparison plot saved to: {save_path}")

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("K-Fold Cross-Validation Trainer")
    print("=" * 80)
    print("\nThis module provides the KFoldTrainer class for K-fold training.")
    print("\nExample usage:")
    print("""
    from training.kfold_trainer import KFoldTrainer
    from models import EfficientNetB2UNetAttention
    
    trainer = KFoldTrainer(
        model_class=EfficientNetB2UNetAttention,
        dataset=train_dataset,
        device=device,
        k_folds=5,
        batch_size=8,
        learning_rate=5e-5,
        num_epochs=100
    )
    
    results = trainer.train()
    trainer.print_summary(results)
    trainer.save_summary(results, 'kfold_results.csv')
    """)
    print("=" * 80)