"""
Data Augmentation Utilities for Arteriolar Hyalinosis Segmentation.

This module provides augmentation pipelines using Albumentations library
for improving model generalization.
"""
import albumentations as A
from albumentations import (
    HorizontalFlip,
    VerticalFlip,
    Rotate,
    RandomBrightnessContrast,
    CoarseDropout,
    GaussNoise,
    ElasticTransform,
    GridDistortion,
    OpticalDistortion,
    Compose
)

# ============================================================================
# AUGMENTATION PIPELINES
# ============================================================================

def get_training_augmentation(p=1.0):
    """
    Get augmentation pipeline for training data. 
    
    Applies random transformations to improve model robustness:
    - Horizontal flips
    - Brightness/contrast adjustments
    - Coarse dropout (cutout)
    
    Args:
        p: Probability of applying the entire pipeline (default: 1.0)
    
    Returns:
        albumentations.Compose: Augmentation pipeline

    """
    return Compose([
        HorizontalFlip(p=0.5),
        RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        CoarseDropout(
            max_holes=10,
            max_height=32,
            max_width=32,
            min_holes=5,
            min_height=16,
            min_width=16,
            fill_value=0,
            p=0.5
        ),
    ], p=p)


def get_advanced_training_augmentation(p=1.0):
    """
    Get advanced augmentation pipeline with more transformations.
    
    Includes geometric and color transformations:
    - Flips (horizontal and vertical)
    - Rotations
    - Elastic distortions
    - Brightness/contrast
    - Gaussian noise
    - Coarse dropout
    
    Use this for more aggressive augmentation when you have limited data.
    
    Args:
        p: Probability of applying the entire pipeline (default: 1.0)
    
    Returns:
        albumentations.Compose: Advanced augmentation pipeline
    """
    return Compose([
        # Geometric transformations
        HorizontalFlip(p=0.5),
        VerticalFlip(p=0.3),
        Rotate(limit=20, p=0.5),
        
        # Elastic distortions
        ElasticTransform(
            alpha=1,
            sigma=50,
            alpha_affine=50,
            p=0.3
        ),
        GridDistortion(p=0.3),
        OpticalDistortion(
            distort_limit=0.5,
            shift_limit=0.5,
            p=0.3
        ),
        
        # Color transformations
        RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        
        # Noise
        GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        
        # Dropout
        CoarseDropout(
            max_holes=10,
            max_height=32,
            max_width=32,
            min_holes=5,
            min_height=16,
            min_width=16,
            fill_value=0,
            p=0.5
        ),
    ], p=p)

def get_light_augmentation(p=1.0):
    """
    Get light augmentation pipeline with minimal transformations.
    
    Only applies horizontal flips and slight brightness adjustments.
    Use this when you want minimal augmentation.
    
    Args:
        p: Probability of applying the entire pipeline (default: 1.0)
    
    Returns:
        albumentations.Compose: Light augmentation pipeline
    """
    return Compose([
        HorizontalFlip(p=0.5),
        RandomBrightnessContrast(
            brightness_limit=0.1,
            contrast_limit=0.1,
            p=0.3
        ),
    ], p=p)


# ============================================================================
# CUSTOM AUGMENTATION BUILDERS
# ============================================================================

def build_custom_augmentation(
    horizontal_flip=True,
    vertical_flip=False,
    rotate=False,
    brightness_contrast=True,
    coarse_dropout=True,
    gaussian_noise=False,
    elastic_transform=False,
    p=1.0
):
    """
    Build a custom augmentation pipeline.
    
    This function allows you to select which augmentations to include.
    
    Args:
        horizontal_flip: Apply horizontal flips (default: True)
        vertical_flip: Apply vertical flips (default: False)
        rotate: Apply rotations (default: False)
        brightness_contrast: Apply brightness/contrast adjustments (default: True)
        coarse_dropout: Apply coarse dropout (default: True)
        gaussian_noise: Apply Gaussian noise (default: False)
        elastic_transform: Apply elastic transformations (default: False)
        p: Overall probability of applying pipeline (default: 1.0)
    
    Returns:
        albumentations.Compose: Custom augmentation pipeline
    """
    transforms = []
    
    if horizontal_flip:
        transforms.append(HorizontalFlip(p=0.5))
    
    if vertical_flip:
        transforms.append(VerticalFlip(p=0.5))
    
    if rotate:
        transforms.append(Rotate(limit=20, p=0.5))
    
    if elastic_transform:
        transforms.append(ElasticTransform(
            alpha=1,
            sigma=50,
            alpha_affine=50,
            p=0.3
        ))
    
    if brightness_contrast:
        transforms.append(RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ))
    
    if gaussian_noise:
        transforms.append(GaussNoise(var_limit=(10.0, 50.0), p=0.3))
    
    if coarse_dropout:
        transforms.append(CoarseDropout(
            max_holes=10,
            max_height=32,
            max_width=32,
            min_holes=5,
            min_height=16,
            min_width=16,
            fill_value=0,
            p=0.5
        ))
    
    return Compose(transforms, p=p)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def apply_augmentation(image, mask, augmentation_pipeline):
    """
    Apply augmentation pipeline to image and mask.
    
    Args:
        image: Input image (numpy array)
        mask: Input mask (numpy array)
        augmentation_pipeline: Albumentations pipeline
    
    Returns:
        tuple: (augmented_image, augmented_mask)
 
    """
    if augmentation_pipeline is None:
        return image, mask
    
    augmented = augmentation_pipeline(image=image, mask=mask)
    return augmented['image'], augmented['mask']


def visualize_augmentation(image, mask, augmentation_pipeline, num_samples=4, save_path=None):
    """
    Visualize the effect of augmentation on an image-mask pair.
    
    Creates a grid showing original and augmented versions.
    
    Args:
        image: Input image (numpy array, RGB)
        mask: Input mask (numpy array, grayscale)
        augmentation_pipeline: Albumentations pipeline
        num_samples: Number of augmented samples to show (default: 4)
        save_path: Optional path to save visualization (default: None)

    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Create figure
    fig, axes = plt.subplots(2, num_samples + 1, figsize=(4 * (num_samples + 1), 8))
    
    # Show original
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    axes[1, 0].imshow(mask, cmap='gray')
    axes[1, 0].set_title('Original Mask')
    axes[1, 0].axis('off')
    
    # Show augmented versions
    for i in range(num_samples):
        augmented = augmentation_pipeline(image=image, mask=mask)
        aug_image = augmented['image']
        aug_mask = augmented['mask']
        
        axes[0, i + 1].imshow(aug_image)
        axes[0, i + 1].set_title(f'Augmented {i + 1}')
        axes[0, i + 1].axis('off')
        
        axes[1, i + 1].imshow(aug_mask, cmap='gray')
        axes[1, i + 1].set_title(f'Augmented {i + 1}')
        axes[1, i + 1].axis('off')
    
    plt.suptitle('Augmentation Visualization', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

def get_augmentation_info(augmentation_pipeline):
    """
    Print information about an augmentation pipeline.
    
    Args:
        augmentation_pipeline: Albumentations pipeline
    """
    if augmentation_pipeline is None:
        print("No augmentation pipeline (None)")
        return
    
    print("=" * 80)
    print("AUGMENTATION PIPELINE")
    print("=" * 80)
    
    if hasattr(augmentation_pipeline, 'transforms'):
        print(f"Number of transforms: {len(augmentation_pipeline.transforms)}")
        print("\nTransforms:")
        for i, transform in enumerate(augmentation_pipeline.transforms, 1):
            transform_name = transform.__class__.__name__
            prob = getattr(transform, 'p', 'N/A')
            print(f"  {i}. {transform_name} (p={prob})")
    else:
        print("Pipeline structure not available")
    
    print("=" * 80)

# ============================================================================
# PRESET CONFIGURATIONS
# ============================================================================

AUGMENTATION_PRESETS = {
    'light': get_light_augmentation,
    'standard': get_training_augmentation,
    'advanced': get_advanced_training_augmentation,
}

def get_augmentation_by_name(preset_name='standard'):
    """
    Get augmentation pipeline by preset name.
    
    Args:
        preset_name: Name of preset ('none', 'light', 'standard', 'advanced')
    
    Returns:
        Augmentation pipeline or None
    
    Example:
        >>> aug = get_augmentation_by_name('standard')
        >>> aug = get_augmentation_by_name('advanced')
    """
    if preset_name not in AUGMENTATION_PRESETS:
        available = ', '.join(AUGMENTATION_PRESETS.keys())
        raise ValueError(
            f"Unknown preset '{preset_name}'. Available: {available}"
        )
    
    return AUGMENTATION_PRESETS[preset_name]()

def list_augmentation_presets():
    """List all available augmentation presets."""
    print("=" * 80)
    print("AVAILABLE AUGMENTATION PRESETS")
    print("=" * 80)
    print("\n1. 'none' - No augmentation (for validation/test)")
    print("2. 'light' - Minimal augmentation (flips + slight brightness)")
    print("3. 'standard' - Standard augmentation (default for training)")
    print("4. 'advanced' - Aggressive augmentation (for limited data)")
    print("\nUsage:")
    print("  aug = get_augmentation_by_name('standard')")
    print("=" * 80)

if __name__ == "__main__":
    # Test augmentation pipelines
    import cv2
    import numpy as np
    
    print("Testing augmentation pipelines...\n")
    
    # List available presets
    list_augmentation_presets()
    
    # Create dummy data for testing
    print("\nCreating test data...")
    test_image = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
    test_mask = np.random.randint(0, 2, (800, 800), dtype=np.uint8) * 255
    
    # Test each preset
    print("\nTesting presets:")
    for preset_name in AUGMENTATION_PRESETS.keys():
        aug = get_augmentation_by_name(preset_name)
        print(f"\n{preset_name.upper()} preset:")
        get_augmentation_info(aug)
    
    # Test custom augmentation
    print("\nTesting custom augmentation builder...")
    custom_aug = build_custom_augmentation(
        horizontal_flip=True,
        rotate=True,
        brightness_contrast=True,
        coarse_dropout=False
    )
    get_augmentation_info(custom_aug)
    
    print("\n✓ All tests completed successfully!")