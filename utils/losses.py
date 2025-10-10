"""
Loss Functions for Segmentation.

This module provides various loss functions commonly used for
medical image segmentation tasks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# DICE LOSS
# ============================================================================

class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.
    
    Dice loss is particularly useful for imbalanced datasets where
    the foreground class is much smaller than the background.
    
    Formula:
        DiceLoss = 1 - (2 * |X ∩ Y| + smooth) / (|X| + |Y| + smooth)
    """
    
    def __init__(self, smooth=1e-5):
        """
        Args:
            smooth: Smoothing constant for numerical stability
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predicted logits [B, C, H, W]
            targets: Ground truth masks [B, C, H, W]
        
        Returns:
            Dice loss value
        """
        # Apply sigmoid to get probabilities
        inputs = torch.sigmoid(inputs)
        
        # Flatten
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        # Calculate Dice coefficient
        intersection = torch.sum(inputs * targets)
        dice = (2.0 * intersection + self.smooth) / (
            torch.sum(inputs) + torch.sum(targets) + self.smooth
        )
        
        # Return Dice loss
        return 1 - dice

# ============================================================================
# FOCAL LOSS
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focal loss applies a modulating term to the cross entropy loss to
    focus learning on hard examples.
    
    Formula:
        FL = -α * (1 - p_t)^γ * log(p_t)
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        """
        Args:
            alpha: Weighting factor for class balance
            gamma: Focusing parameter (higher = more focus on hard examples)
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predicted logits [B, C, H, W]
            targets: Ground truth masks [B, C, H, W]
        
        Returns:
            Focal loss value
        """
        # Calculate BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )
        
        # Calculate probabilities
        probs = torch.sigmoid(inputs)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        
        # Calculate focal loss
        focal_loss = (1 - p_t) ** self.gamma * bce_loss
        
        # Apply alpha weighting
        if self.alpha >= 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_loss = alpha_t * focal_loss
        
        return torch.mean(focal_loss)

# ============================================================================
# TVERSKY LOSS
# ============================================================================

class TverskyLoss(nn.Module):
    """
    Tversky Loss for handling class imbalance.
    
    Tversky loss is a generalization of Dice loss that allows
    controlling the balance between false positives and false negatives.
    
    Formula:
        TL = 1 - (TP + smooth) / (TP + α*FP + β*FN + smooth)
    
    When α=β=0.5, it becomes Dice loss.
    When α=β=1.0, it becomes IoU (Jaccard) loss.
    """
    
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-5):
        """
        Args:
            alpha: Weight for false positives
            beta: Weight for false negatives
            smooth: Smoothing constant
        """
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predicted logits [B, C, H, W]
            targets: Ground truth masks [B, C, H, W]
        
        Returns:
            Tversky loss value
        """
        # Apply sigmoid
        inputs = torch.sigmoid(inputs)
        
        # Flatten
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        # Calculate TP, FP, FN
        tp = torch.sum(inputs * targets)
        fp = torch.sum(inputs * (1 - targets))
        fn = torch.sum((1 - inputs) * targets)
        
        # Calculate Tversky index
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        
        return 1 - tversky

# ============================================================================
# FOCAL TVERSKY LOSS
# ============================================================================

class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss combines Tversky and Focal losses.
    
    This loss is particularly effective for highly imbalanced segmentation tasks.
    
    Formula:
        FTL = (1 - Tversky)^γ
    """
    
    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1e-5):
        """
        Args:
            alpha: Weight for false positives in Tversky
            beta: Weight for false negatives in Tversky
            gamma: Focusing parameter
            smooth: Smoothing constant
        """
        super(FocalTverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predicted logits [B, C, H, W]
            targets: Ground truth masks [B, C, H, W]
        
        Returns:
            Focal Tversky loss value
        """
        # Apply sigmoid
        inputs = torch.sigmoid(inputs)
        
        # Flatten
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        # Calculate TP, FP, FN
        tp = torch.sum(inputs * targets)
        fp = torch.sum(inputs * (1 - targets))
        fn = torch.sum((1 - inputs) * targets)
        
        # Calculate Tversky index
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        
        # Apply focal modulation
        focal_tversky_loss = torch.pow((1 - tversky), self.gamma)
        
        return focal_tversky_loss

# ============================================================================
# COMBINED LOSS
# ============================================================================

class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice Loss.
    
    This is the primary loss function used in the hyalinosis segmentation project.
    It combines the benefits of both BCE (pixel-wise) and Dice (region-based) losses.
    
    Formula:
        CombinedLoss = α * BCE + β * DiceLoss
    """
    
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        """
        Args:
            bce_weight: Weight for BCE loss (default: 0.5)
            dice_weight: Weight for Dice loss (default: 0.5)
        """
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predicted logits [B, C, H, W]
            targets: Ground truth masks [B, C, H, W]
        
        Returns:
            Combined loss value
        """
        bce_loss = self.bce(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        
        combined = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        return combined

# ============================================================================
# BOUNDARY LOSS
# ============================================================================

class BoundaryLoss(nn.Module):
    """
    Boundary Loss for focusing on boundary regions.
    
    This loss emphasizes pixels near the boundary of objects,
    which is useful for precise segmentation.
    """
    
    def __init__(self, theta0=3, theta=5):
        """
        Args:
            theta0: Inner boundary width
            theta: Outer boundary width
        """
        super(BoundaryLoss, self).__init__()
        self.theta0 = theta0
        self.theta = theta
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predicted probabilities [B, C, H, W]
            targets: Ground truth masks [B, C, H, W]
        
        Returns:
            Boundary loss value
        """
        # Apply sigmoid
        inputs = torch.sigmoid(inputs)
        
        # Calculate boundary map using morphological operations
        # (Simplified version - full implementation would use distance transforms)
        kernel_size = 3
        max_pool = F.max_pool2d(targets, kernel_size, stride=1, padding=1)
        min_pool = -F.max_pool2d(-targets, kernel_size, stride=1, padding=1)
        boundary = max_pool - min_pool
        
        # Calculate weighted loss
        loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        weighted_loss = loss * (1 + boundary)
        
        return torch.mean(weighted_loss)

# ============================================================================
# LOSS FUNCTION FACTORY
# ============================================================================

def get_loss_function(loss_name='combined', **kwargs):
    """
    Factory function to get loss function by name.
    
    Args:
        loss_name: Name of loss function
        **kwargs: Additional arguments for the loss function
    
    Returns:
        Loss function instance
    
    Available losses:
        - 'bce': Binary Cross Entropy
        - 'dice': Dice Loss
        - 'focal': Focal Loss
        - 'tversky': Tversky Loss
        - 'focal_tversky': Focal Tversky Loss
        - 'combined': Combined BCE + Dice (recommended)
        - 'boundary': Boundary Loss
    """
    loss_functions = {
        'bce': lambda: nn.BCEWithLogitsLoss(),
        'dice': lambda: DiceLoss(**kwargs),
        'focal': lambda: FocalLoss(**kwargs),
        'tversky': lambda: TverskyLoss(**kwargs),
        'focal_tversky': lambda: FocalTverskyLoss(**kwargs),
        'combined': lambda: CombinedLoss(**kwargs),
        'boundary': lambda: BoundaryLoss(**kwargs),
    }
    
    if loss_name not in loss_functions:
        available = ', '.join(loss_functions.keys())
        raise ValueError(
            f"Unknown loss function '{loss_name}'. Available: {available}"
        )
    
    return loss_functions[loss_name]()

def list_loss_functions():
    """Print all available loss functions with descriptions."""
    print("=" * 80)
    print("AVAILABLE LOSS FUNCTIONS")
    print("=" * 80)
    print("\n1. 'bce' - Binary Cross Entropy")
    print("   Standard pixel-wise loss")
    print("\n2. 'dice' - Dice Loss")
    print("   Region-based loss, good for imbalanced data")
    print("\n3. 'focal' - Focal Loss")
    print("   Focuses on hard examples")
    print("\n4. 'tversky' - Tversky Loss")
    print("   Generalizes Dice loss with FP/FN weighting")
    print("\n5. 'focal_tversky' - Focal Tversky Loss")
    print("   Combines Tversky and Focal losses")
    print("\n6. 'combined' - Combined BCE + Dice (RECOMMENDED)")
    print("   Best of both pixel-wise and region-based losses")
    print("\n7. 'boundary' - Boundary Loss")
    print("   Emphasizes boundary regions")
    print("\n" + "=" * 80)
    print("Usage:")
    print("  loss_fn = get_loss_function('combined', bce_weight=0.5, dice_weight=0.5)")
    print("=" * 80)

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Loss Functions Module")
    print("=" * 80)
    
    # List available loss functions
    list_loss_functions()
    
    # Test loss functions
    print("\n\nTesting loss functions...")
    inputs = torch.randn(2, 1, 64, 64)
    targets = torch.randint(0, 2, (2, 1, 64, 64)).float()
    
    print("\nInput shape:", inputs.shape)
    print("Target shape:", targets.shape)
    
    # Test each loss
    losses_to_test = ['bce', 'dice', 'focal', 'tversky', 'focal_tversky', 'combined']
    
    print("\nLoss values:")
    for loss_name in losses_to_test:
        loss_fn = get_loss_function(loss_name)
        loss_value = loss_fn(inputs, targets)
        print(f"  {loss_name:15s}: {loss_value.item():.4f}")
    
    print("\n✓ All tests completed successfully!")