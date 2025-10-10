"""
Model architectures for Arteriolar Hyalinosis Segmentation.

This module contains various U-Net based architectures:
- EfficientNet-based U-Net (PRIMARY MODEL - recommended for production)
- Original U-Net variants (for comparison and research)
"""

# Primary model - EfficientNet-based U-Net
from .efficientnet_unet import (
    EfficientNetB2UNetAttention,  # Full model with all attention gates
    EfficientNetB2UNetLight,      # Lighter variant with fewer attention gates
)

# Alternative models - Original U-Net architectures
from .unet import (
    UNET,                  # Basic U-Net
    UNETWithAttention,     # U-Net with attention gates
    ConvBlock,             # Reusable convolutional block
    EncoderBlock,          # Encoder building block
    DecoderBlock,          # Decoder building block
    AttentionGate,         # Attention gate module
)

# Define what's available when doing "from models import *"
__all__ = [
    # Primary models
    'EfficientNetB2UNetAttention',
    'EfficientNetB2UNetLight',
    
    # Alternative models
    'UNET',
    'UNETWithAttention',
    
    # Building blocks
    'ConvBlock',
    'EncoderBlock',
    'DecoderBlock',
    'AttentionGate',
]

# Model registry for easy access
MODEL_REGISTRY = {
    # Primary models (EfficientNet-based)
    'efficientnet_b2_unet_full': EfficientNetB2UNetAttention,
    'efficientnet_b2_unet_light': EfficientNetB2UNetLight,
    
    # Alternative models
    'unet': UNET,
    'unet_attention': UNETWithAttention,
}


def get_model(model_name, num_classes=1, pretrained=True, **kwargs):
    """
    Factory function to get a model by name.
    
    Args:
        model_name: Name of the model (e.g., 'efficientnet_b2_unet_full')
        num_classes: Number of output classes (default: 1 for binary segmentation)
        pretrained: Whether to use pretrained encoder weights (for EfficientNet models)
        **kwargs: Additional arguments to pass to the model
    
    Returns:
        torch.nn.Module: Initialized model
    
    Example:
        >>> model = get_model('efficientnet_b2_unet_full', num_classes=1, pretrained=True)
        >>> model = get_model('unet', num_classes=1)
    """
    if model_name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Model '{model_name}' not found. Available models: {available}"
        )
    
    model_class = MODEL_REGISTRY[model_name]
    
    # EfficientNet models support pretrained weights
    if 'efficientnet' in model_name:
        return model_class(num_classes=num_classes, pretrained=pretrained, **kwargs)
    else:
        return model_class(num_classes, **kwargs)


def list_models():
    """
    List all available models.
    
    Returns:
        list: List of available model names
    """
    return list(MODEL_REGISTRY.keys())


def print_model_info():
    """Print information about all available models."""
    print("=" * 80)
    print("AVAILABLE MODELS")
    print("=" * 80)
    print("\nPrimary Models (EfficientNet-based):")
    print("  • efficientnet_b2_unet_full  - Full model with all attention gates")
    print("  • efficientnet_b2_unet_light - Lighter model with fewer attention gates")
    print("\nAlternative Models (for comparison):")
    print("  • unet                       - Basic U-Net architecture")
    print("  • unet_attention             - U-Net with attention gates")
    print("\nRecommended: efficientnet_b2_unet_full")
    print("=" * 80)