"""
Data Preparation Utilities for Arteriolar Hyalinosis Segmentation.

This module provides functions for:
- Loading image and mask paths
- Splitting data into train/val/test sets
- Saving processed datasets with augmentation
- Preparing data for K-fold cross-validation
"""
import os
import cv2
import shutil
import numpy as np
from pathlib import Path
from glob import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from .augmentation import get_training_augmentation

# ============================================================================
# DATA LOADING
# ============================================================================

def load_data_paths(data_dir, image_subdir='images', mask_subdir='masks'):
    """
    Load paths to all images and masks in a directory.
    
    Args:
        data_dir: Root directory containing image and mask subdirectories
        image_subdir: Name of images subdirectory (default: 'images')
        mask_subdir: Name of masks subdirectory (default: 'masks')
    
    Returns:
        tuple: (image_paths, mask_paths) - sorted lists of file paths
 
    """
    data_dir = Path(data_dir)
    
    # Get all image files
    images_path = data_dir / image_subdir
    masks_path = data_dir / mask_subdir
    
    if not images_path.exists():
        raise FileNotFoundError(f"Images directory not found: {images_path}")
    if not masks_path.exists():
        raise FileNotFoundError(f"Masks directory not found: {masks_path}")
    
    # Load and sort paths
    images = sorted(glob(str(images_path / '*.png')))
    masks = sorted(glob(str(masks_path / '*.png')))
    
    # Verify counts match
    if len(images) != len(masks):
        raise ValueError(
            f"Mismatch: {len(images)} images != {len(masks)} masks"
        )
    
    return images, masks


def verify_data_pairing(image_paths, mask_paths):
    """
    Verify that image and mask paths are correctly paired.
    
    Args:
        image_paths: List of image file paths
        mask_paths: List of mask file paths
    
    Returns:
        bool: True if all pairs match, False otherwise
    """
    if len(image_paths) != len(mask_paths):
        print(f"✗ Length mismatch: {len(image_paths)} != {len(mask_paths)}")
        return False
    
    mismatches = []
    for img_path, mask_path in zip(image_paths, mask_paths):
        img_name = Path(img_path).stem
        mask_name = Path(mask_path).stem
        
        if img_name != mask_name:
            mismatches.append((img_name, mask_name))
    
    if mismatches:
        print(f"✗ Found {len(mismatches)} mismatched pairs:")
        for img, mask in mismatches[:5]:
            print(f"  {img} != {mask}")
        return False
    
    print(f"✓ All {len(image_paths)} image-mask pairs verified")
    return True


# ============================================================================
# DATA SPLITTING
# ============================================================================

def split_dataset(images, masks, val_split=0.15, test_split=0.10, seed=42):
    """
    Split dataset into train, validation, and test sets.
    
    Args:
        images: List of image paths
        masks: List of mask paths
        val_split: Fraction for validation set (default: 0.15)
        test_split: Fraction for test set (default: 0.10)
        seed: Random seed for reproducibility (default: 42)
    
    Returns:
        dict: Dictionary with keys 'train', 'val', 'test', each containing
              tuple of (image_paths, mask_paths)
    
    Example:
        >>> splits = split_dataset(images, masks, val_split=0.15, test_split=0.10)
        >>> train_imgs, train_masks = splits['train']
        >>> print(f"Training samples: {len(train_imgs)}")
    """
    # First split off test set
    train_val_x, test_x = train_test_split(
        images, test_size=test_split, random_state=seed
    )
    train_val_y, test_y = train_test_split(
        masks, test_size=test_split, random_state=seed
    )
    
    # Then split train into train and validation
    train_x, val_x = train_test_split(
        train_val_x, test_size=val_split, random_state=seed
    )
    train_y, val_y = train_test_split(
        train_val_y, test_size=val_split, random_state=seed
    )
    
    print(f"Data split:")
    print(f"  Train: {len(train_x)} samples ({100*(1-val_split-test_split):.1f}%)")
    print(f"  Val:   {len(val_x)} samples ({100*val_split:.1f}%)")
    print(f"  Test:  {len(test_x)} samples ({100*test_split:.1f}%)")
    
    return {
        'train': (train_x, train_y),
        'val': (val_x, val_y),
        'test': (test_x, test_y)
    }


def prepare_kfold_dataset(images, masks, test_split=0.10, seed=42):
    """
    Prepare dataset for K-fold cross-validation.
    
    Holds out a test set, returns the remaining data for K-fold splitting.
    
    Args:
        images: List of image paths
        masks: List of mask paths
        test_split: Fraction to hold out for testing (default: 0.10)
        seed: Random seed for reproducibility (default: 42)
    
    Returns:
        tuple: ((train_val_images, train_val_masks), (test_images, test_masks))
    
    Example:
        >>> (train_val_x, train_val_y), (test_x, test_y) = prepare_kfold_dataset(images, masks)
        >>> # Use train_val data for K-fold, test data for final evaluation
    """
    train_val_x, test_x = train_test_split(
        images, test_size=test_split, random_state=seed
    )
    train_val_y, test_y = train_test_split(
        masks, test_size=test_split, random_state=seed
    )
    
    print(f"K-Fold preparation:")
    print(f"  Train+Val: {len(train_val_x)} samples (for K-fold splitting)")
    print(f"  Test:      {len(test_x)} samples (held out)")
    
    return (train_val_x, train_val_y), (test_x, test_y)


# ============================================================================
# DATA SAVING WITH AUGMENTATION
# ============================================================================

def save_dataset(images, masks, save_dir, augment=False, augmentation_factor=3):
    """
    Save dataset to disk with optional augmentation.
    
    If augment=True, saves original + augmented versions of each image.
    
    Args:
        images: List of image paths to save
        masks: List of corresponding mask paths
        save_dir: Directory to save processed data
        augment: Whether to apply augmentation (default: False)
        augmentation_factor: Number of augmented versions per image (default: 3)

    """
    save_dir = Path(save_dir)
    images_dir = save_dir / 'images'
    masks_dir = save_dir / 'masks'
    
    # Create directories
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    
    # Get augmentation pipeline if needed
    if augment:
        aug_pipeline = get_training_augmentation()
        print(f"Applying augmentation (factor: {augmentation_factor + 1}x)")
    
    # Process each image-mask pair
    for img_path, mask_path in tqdm(zip(images, masks), total=len(images), desc="Saving"):
        # Load image and mask
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)
        
        if image is None or mask is None:
            print(f"Warning: Failed to load {img_path} or {mask_path}")
            continue
        
        # Get base filename
        base_name = Path(img_path).stem
        ext = Path(img_path).suffix
        
        # Prepare list of versions to save
        versions = [(image, mask)]  # Original
        
        if augment:
            # Generate augmented versions
            for i in range(augmentation_factor):
                augmented = aug_pipeline(image=image, mask=mask)
                aug_img = augmented['image']
                aug_mask = augmented['mask']
                versions.append((aug_img, aug_mask))
        
        # Save all versions
        for idx, (img, msk) in enumerate(versions):
            if augment:
                filename = f"{base_name}_{idx}{ext}"
            else:
                filename = f"{base_name}{ext}"
            
            save_img_path = images_dir / filename
            save_mask_path = masks_dir / filename
            
            cv2.imwrite(str(save_img_path), img)
            cv2.imwrite(str(save_mask_path), msk)
    
    # Print summary
    saved_count = len(list(images_dir.glob('*')))
    print(f"✓ Saved {saved_count} images to {save_dir}")


# ============================================================================
# COMPLETE DATASET PREPARATION PIPELINE
# ============================================================================

def prepare_full_dataset(data_path, dataset_path, val_split=0.15, test_split=0.10, 
                        augment_train=True, seed=42):
    """
    Complete pipeline to prepare train/val/test datasets from raw data.
    
    This function:
    1. Loads all images and masks from data_path
    2. Splits into train/val/test
    3. Saves to dataset_path with augmentation on training set
    
    Args:
        data_path: Path to raw data directory (with 'images' and 'masks' subdirs)
        dataset_path: Path where processed dataset will be saved
        val_split: Validation split ratio (default: 0.15)
        test_split: Test split ratio (default: 0.10)
        augment_train: Whether to augment training data (default: True)
        seed: Random seed (default: 42)
    
    Returns:
        dict: Statistics about the prepared dataset

    """
    print("=" * 80)
    print("DATASET PREPARATION PIPELINE")
    print("=" * 80)
    
    # Load data paths
    print("\n1. Loading data paths...")
    images, masks = load_data_paths(data_path)
    print(f"   Found {len(images)} images and {len(masks)} masks")
    
    # Verify pairing
    print("\n2. Verifying data pairing...")
    verify_data_pairing(images, masks)
    
    # Split dataset
    print(f"\n3. Splitting dataset (val={val_split}, test={test_split})...")
    splits = split_dataset(images, masks, val_split, test_split, seed)
    
    # Save splits
    print("\n4. Saving datasets...")
    
    print("   Saving training set (with augmentation)...")
    train_x, train_y = splits['train']
    save_dataset(train_x, train_y, Path(dataset_path) / 'train', augment=augment_train)
    
    print("   Saving validation set...")
    val_x, val_y = splits['val']
    save_dataset(val_x, val_y, Path(dataset_path) / 'val', augment=False)
    
    print("   Saving test set...")
    test_x, test_y = splits['test']
    save_dataset(test_x, test_y, Path(dataset_path) / 'test', augment=False)
    
    # Statistics
    stats = {
        'original_samples': len(images),
        'train_original': len(train_x),
        'train_saved': len(list((Path(dataset_path) / 'train' / 'images').glob('*'))),
        'val_samples': len(val_x),
        'test_samples': len(test_x),
        'augmentation_applied': augment_train
    }
    
    print("\n" + "=" * 80)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 80)
    print(f"Original samples: {stats['original_samples']}")
    print(f"Training set: {stats['train_saved']} samples (augmented)")
    print(f"Validation set: {stats['val_samples']} samples")
    print(f"Test set: {stats['test_samples']} samples")
    print(f"Dataset saved to: {dataset_path}")
    print("=" * 80)
    
    return stats

if __name__ == "__main__":
    # Test the data preparation functions
    import sys
    
    if len(sys.argv) > 2:
        data_path = sys.argv[1]
        dataset_path = sys.argv[2]
    else:
        print("Usage: python data_preparation.py <data_path> <dataset_path>")
        print("\nUsing default paths for testing...")
        data_path = "/orange/pinaki.sarder/durgasrit.dongla/Arteriolar_Hyalinosis_Segmentation/DN_R01/data"
        dataset_path = "/orange/pinaki.sarder/durgasrit.dongla/Arteriolar_Hyalinosis_Segmentation/dataset"
    
    # Run preparation pipeline
    stats = prepare_full_dataset(
        data_path=data_path,
        dataset_path=dataset_path,
        val_split=0.15,
        test_split=0.10,
        augment_train=True,
        seed=42
    )