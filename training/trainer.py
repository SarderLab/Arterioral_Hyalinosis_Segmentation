"""
Training and Validation Functions for Hyalinosis Segmentation.

This module provides functions for training and validating segmentation models.
"""
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_metrics(masks, predictions):
    """
    Calculate segmentation metrics.
    
    Args:
        masks: Ground truth masks [B, 1, H, W] (binary)
        predictions: Predicted masks [B, 1, H, W] (binary)
    
    Returns:
        dict: Dictionary containing accuracy, precision, recall, dice, IoU, etc.
    """
    # Flatten tensors
    masks = masks.view(-1).long()
    predictions = predictions.view(-1).long()
    
    # Calculate confusion matrix elements
    tp = torch.sum((predictions == 1) & (masks == 1)).float()
    tn = torch.sum((predictions == 0) & (masks == 0)).float()
    fp = torch.sum((predictions == 1) & (masks == 0)).float()
    fn = torch.sum((predictions == 0) & (masks == 1)).float()
    
    # Calculate metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-7)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    specificity = tn / (tn + fp + 1e-7)
    
    # Dice coefficient
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
    
    # IoU (Jaccard)
    iou = tp / (tp + fp + fn + 1e-7)
    
    # F1 score
    f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
    
    return {
        'accuracy': accuracy.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'specificity': specificity.item(),
        'dice': dice.item(),
        'iou': iou.item(),
        'f1': f1.item(),
    }

def get_predictions(logits, threshold=0.5):
    """
    Convert logits to binary predictions.
    
    Args:
        logits: Model output logits [B, 1, H, W]
        threshold: Threshold for binary classification (default: 0.5)
    
    Returns:
        Binary predictions [B, 1, H, W]
    """
    probs = torch.sigmoid(logits)
    predictions = (probs > threshold).long()
    return predictions

# ============================================================================
# TRAINING EPOCH
# ============================================================================

def train_epoch(model, dataloader, loss_fn, optimizer, device, scaler=None, 
                threshold=0.5, max_grad_norm=1.0):
    """
    Train model for one epoch.
    
    Args:
        model: PyTorch model
        dataloader: Training data loader
        loss_fn: Loss function
        optimizer: Optimizer
        device: Device to train on
        scaler: GradScaler for mixed precision (optional)
        threshold: Threshold for binary predictions
        max_grad_norm: Maximum gradient norm for clipping
    
    Returns:
        dict: Training metrics for the epoch
    """
    model.train()
    
    # Initialize metrics
    total_loss = 0.0
    total_samples = 0
    
    metrics_sum = {
        'accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'specificity': 0.0,
        'dice': 0.0,
        'iou': 0.0,
        'f1': 0.0,
    }
    
    # Training loop
    loop = tqdm(dataloader, desc="Training", leave=False)
    for images, masks, names in loop:
        # Move to device
        images = images.to(device).float()
        masks = masks.to(device).float()
        
        # Forward pass with mixed precision if available
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = loss_fn(logits, masks)
            
            # Backward pass
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        else:
            # Standard precision
            logits = model(images)
            loss = loss_fn(logits, masks)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
        
        # Calculate metrics
        predictions = get_predictions(logits, threshold)
        batch_metrics = calculate_metrics(masks, predictions)
        
        # Accumulate metrics
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        
        for key in metrics_sum:
            metrics_sum[key] += batch_metrics[key] * batch_size
        
        # Update progress bar
        loop.set_postfix(
            loss=loss.item(),
            dice=batch_metrics['dice']
        )
    
    # Calculate average metrics
    avg_loss = total_loss / total_samples
    avg_metrics = {key: value / total_samples for key, value in metrics_sum.items()}
    avg_metrics['loss'] = avg_loss
    
    return avg_metrics

# ============================================================================
# VALIDATION EPOCH
# ============================================================================

def validate_epoch(model, dataloader, loss_fn, device, threshold=0.5):
    """
    Validate model for one epoch.
    
    Args:
        model: PyTorch model
        dataloader: Validation data loader
        loss_fn: Loss function
        device: Device to validate on
        threshold: Threshold for binary predictions
    
    Returns:
        dict: Validation metrics for the epoch
    """
    model.eval()
    
    # Initialize metrics
    total_loss = 0.0
    total_samples = 0
    
    metrics_sum = {
        'accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'specificity': 0.0,
        'dice': 0.0,
        'iou': 0.0,
        'f1': 0.0,
    }
    
    # Validation loop
    with torch.no_grad():
        loop = tqdm(dataloader, desc="Validation", leave=False)
        for images, masks, names in loop:
            # Move to device
            images = images.to(device).float()
            masks = masks.to(device).float()
            
            # Forward pass
            logits = model(images)
            loss = loss_fn(logits, masks)
            
            # Calculate metrics
            predictions = get_predictions(logits, threshold)
            batch_metrics = calculate_metrics(masks, predictions)
            
            # Accumulate metrics
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
            for key in metrics_sum:
                metrics_sum[key] += batch_metrics[key] * batch_size
            
            # Update progress bar
            loop.set_postfix(
                loss=loss.item(),
                dice=batch_metrics['dice']
            )
    
    # Calculate average metrics
    avg_loss = total_loss / total_samples
    avg_metrics = {key: value / total_samples for key, value in metrics_sum.items()}
    avg_metrics['loss'] = avg_loss
    
    return avg_metrics

# ============================================================================
# FULL TRAINING LOOP
# ============================================================================

def train_model(model, train_loader, val_loader, loss_fn, optimizer, scheduler,
                num_epochs, device, checkpoint_dir, early_stopping_patience=10,
                use_amp=True, threshold=0.5):
    """
    Complete training loop with validation and checkpointing.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        loss_fn: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        num_epochs: Number of epochs to train
        device: Device to train on
        checkpoint_dir: Directory to save checkpoints
        early_stopping_patience: Patience for early stopping
        use_amp: Whether to use automatic mixed precision
        threshold: Threshold for binary predictions
    
    Returns:
        dict: Training history
    """
    # Create checkpoint directory
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize scaler for mixed precision
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == 'cuda' else None
    
    # Training history
    history = {
        'train_loss': [],
        'train_dice': [],
        'train_iou': [],
        'val_loss': [],
        'val_dice': [],
        'val_iou': [],
        'learning_rates': []
    }
    
    # Best model tracking
    best_dice = 0.0
    best_epoch = 0
    patience_counter = 0
    
    print("=" * 80)
    print("STARTING TRAINING")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Mixed Precision: {use_amp}")
    print(f"Early Stopping Patience: {early_stopping_patience}")
    print("=" * 80)
    
    # Training loop
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 80)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, loss_fn, optimizer, device, scaler, threshold
        )
        
        # Validate
        val_metrics = validate_epoch(
            model, val_loader, loss_fn, device, threshold
        )
        
        # Update scheduler
        scheduler.step(val_metrics['loss'])
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store history
        history['train_loss'].append(train_metrics['loss'])
        history['train_dice'].append(train_metrics['dice'])
        history['train_iou'].append(train_metrics['iou'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice'])
        history['val_iou'].append(val_metrics['iou'])
        history['learning_rates'].append(current_lr)
        
        # Print metrics
        print(f"Train - Loss: {train_metrics['loss']:.4f} | "
              f"Dice: {train_metrics['dice']:.4f} | "
              f"IoU: {train_metrics['iou']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f} | "
              f"Dice: {val_metrics['dice']:.4f} | "
              f"IoU: {val_metrics['iou']:.4f}")
        print(f"LR: {current_lr:.2e}")
        
        # Check for improvement
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            checkpoint_path = checkpoint_dir / f"best_model_dice_{epoch}.pth"
            
            # Delete old best checkpoints
            for old_checkpoint in checkpoint_dir.glob("best_model_dice_*.pth"):
                old_checkpoint.unlink()
            
            # Save new best
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'best_dice': best_dice,
            }, checkpoint_path)
            
            print(f"✓ New best model saved! Dice: {best_dice:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{early_stopping_patience}")
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"\nEarly stopping triggered at epoch {epoch + 1}")
            print(f"Best Dice: {best_dice:.4f} at epoch {best_epoch + 1}")
            break
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Best Validation Dice: {best_dice:.4f} at epoch {best_epoch + 1}")
    print(f"Checkpoints saved to: {checkpoint_dir}")
    print("=" * 80)
    
    return history

if __name__ == "__main__":
    print("This module provides training functions.")
    print("Import and use: train_epoch, validate_epoch, train_model")