#!/usr/bin/env python3
"""
K-Fold Cross-Validation Training Script for EfficientNet-based U-Net

This is the primary training script for the hyalinosis segmentation project.
It performs K-fold cross-validation with the EfficientNet-B2 U-Net model.

Usage:
    python scripts/train_kfold.py --model_type full --epochs 100 --k_folds 5
    python scripts/train_kfold.py --model_type light --epochs 80 --batch_size 16
"""
import sys
import argparse
import warnings
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
from glob import glob
from sklearn.model_selection import train_test_split

# Import project modules
from config.config import *
from models.efficientnet_unet import EfficientNetB2UNetAttention, EfficientNetB2UNetLight
from data.dataset import HyalinosisDataset
from data.data_preparation import save_dataset
from training.kfold_trainer import KFoldTrainer
from utils.helpers import set_random_seed, print_device_info

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train EfficientNet-based U-Net with K-Fold Cross-Validation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model arguments
    parser.add_argument(
        '--model_type', 
        type=str, 
        default='full',
        choices=['full', 'light'],
        help="Model variant: 'full' (all attention gates) or 'light' (fewer attention gates)"
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=NUM_EPOCHS,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=BATCH_SIZE,
        help='Batch size'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=LEARNING_RATE,
        help='Learning rate'
    )
    parser.add_argument(
        '--k_folds',
        type=int,
        default=K_FOLDS,
        help='Number of folds for cross-validation'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help='Early stopping patience'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=RANDOM_SEED,
        help='Random seed for reproducibility'
    )
    
    # Path arguments
    parser.add_argument(
        '--data_path',
        type=str,
        default=str(DATA_DIR),
        help='Path to raw data directory'
    )
    parser.add_argument(
        '--dataset_path',
        type=str,
        default=str(DATASET_DIR),
        help='Path to processed dataset directory'
    )
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        default=str(CHECKPOINT_DIR),
        help='Path to save checkpoints'
    )
    parser.add_argument(
        '--files_path',
        type=str,
        default=str(FILES_DIR),
        help='Path to save plots and logs'
    )
    
    # Compute arguments
    parser.add_argument(
        '--num_workers',
        type=int,
        default=NUM_WORKERS,
        help='Number of data loading workers'
    )
    parser.add_argument(
        '--no_amp',
        action='store_true',
        help='Disable automatic mixed precision training'
    )
    
    # Data preparation
    parser.add_argument(
        '--skip_data_prep',
        action='store_true',
        help='Skip data preparation (use existing processed dataset)'
    )
    
    return parser.parse_args()

def prepare_dataset(data_path, dataset_path, test_size=TEST_SPLIT, seed=RANDOM_SEED):
    """
    Prepare and split dataset for K-fold cross-validation.
    
    Args:
        data_path: Path to raw data (images and masks)
        dataset_path: Path to save processed dataset
        test_size: Fraction of data to hold out for testing
        seed: Random seed for reproducibility
    
    Returns:
        tuple: Number of training and test samples
    """
    print("\n" + "=" * 80)
    print("PREPARING DATASET")
    print("=" * 80)
    
    # Load all images and masks
    images = sorted(glob(str(Path(data_path) / 'images' / '*.png')))
    masks = sorted(glob(str(Path(data_path) / 'masks' / '*.png')))
    
    print(f'Found {len(images)} images and {len(masks)} masks')
    
    if len(images) != len(masks):
        raise ValueError(f'Mismatch: {len(images)} images != {len(masks)} masks')
    
    if len(images) == 0:
        raise ValueError(f'No images found in {data_path}/images/')
    
    # Hold out test set (will not be used in K-fold)
    train_val_x, test_x = train_test_split(images, test_size=test_size, random_state=seed)
    train_val_y, test_y = train_test_split(masks, test_size=test_size, random_state=seed)
    
    print(f"\nData split:")
    print(f"  Train+Val: {len(train_val_x)} samples (for K-fold)")
    print(f"  Test:      {len(test_x)} samples (held out)")
    
    # Create dataset directories
    dataset_path = Path(dataset_path)
    for split in ['train', 'test']:
        (dataset_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (dataset_path / split / 'masks').mkdir(parents=True, exist_ok=True)
    
    # Save training set with augmentation (will be split by K-fold)
    print("\nSaving training set (with augmentation)...")
    save_dataset(train_val_x, train_val_y, str(dataset_path / 'train'), augment=True)
    
    # Save test set without augmentation
    print("Saving test set (no augmentation)...")
    save_dataset(test_x, test_y, str(dataset_path / 'test'), augment=False)
    
    print("\n✓ Dataset preparation complete!")
    print("=" * 80)
    
    return len(train_val_x), len(test_x)

def main():
    """Main training function."""
    # Parse arguments
    args = parse_arguments()
    
    # Print header
    print("\n" + "=" * 80)
    print("ARTERIOLAR HYALINOSIS SEGMENTATION - K-FOLD TRAINING")
    print("=" * 80)
    print(f"\nModel: EfficientNetB2-UNet ({args.model_type.upper()})")
    print(f"K-Folds: {args.k_folds}")
    print(f"Epochs per fold: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Random seed: {args.seed}")
    
    # Set random seed for reproducibility
    set_random_seed(args.seed)
    
    # Suppress warnings
    warnings.filterwarnings("ignore")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'=' * 80}")
    print_device_info()
    print("=" * 80)
    
    # Create necessary directories
    print("\nCreating directories...")
    create_directories()
    
    # Prepare dataset (unless skipped)
    if not args.skip_data_prep:
        n_train, n_test = prepare_dataset(
            args.data_path, 
            args.dataset_path,
            test_size=TEST_SPLIT,
            seed=args.seed
        )
    else:
        print("\n✓ Skipping data preparation (using existing dataset)")
    
    # Load full training dataset
    print("\nLoading training dataset...")
    try:
        full_dataset = HyalinosisDataset(str(Path(args.dataset_path) / 'train'))
        print(f"✓ Loaded {len(full_dataset)} training samples (with augmentation)")
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        print("\nPlease ensure the dataset exists at the specified path.")
        print("You can prepare it by running without --skip_data_prep flag.")
        return
    
    # Initialize model based on type
    if args.model_type == 'full':
        model_class = EfficientNetB2UNetAttention
        print("\n✓ Using EfficientNetB2-UNet with FULL attention gates")
    else:
        model_class = EfficientNetB2UNetLight
        print("\n✓ Using EfficientNetB2-UNet LIGHT version (fewer attention gates)")
    
    # Initialize K-Fold trainer
    print("\nInitializing K-Fold trainer...")
    trainer = KFoldTrainer(
        model_class=model_class,
        dataset=full_dataset,
        device=device,
        k_folds=args.k_folds,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        checkpoint_dir=Path(args.checkpoint_path),
        files_dir=Path(args.files_path),
        seed=args.seed,
        patience=args.patience,
        use_amp=not args.no_amp,
        num_workers=args.num_workers
    )
    
    # Run K-Fold cross-validation
    print("\n" + "=" * 80)
    print(f"STARTING {args.k_folds}-FOLD CROSS-VALIDATION")
    print("=" * 80)
    
    try:
        results = trainer.train()
        
        # Print summary
        print("\n")
        trainer.print_summary(results)
        
        # Save summary
        summary_filename = f'kfold_effnetb2_summary_{args.k_folds}folds_{args.model_type}.csv'
        summary_path = Path(args.files_path) / summary_filename
        trainer.save_summary(results, summary_path)
        
        print(f"\n{'=' * 80}")
        print("TRAINING COMPLETE!")
        print("=" * 80)
        print(f"\nCheckpoints saved to: {args.checkpoint_path}")
        print(f"Results saved to: {summary_path}")
        print(f"Plots saved to: {args.files_path}")
        print("\nNext steps:")
        print(f"  1. Evaluate best model: python scripts/evaluate.py --uid <model_uid>")
        print(f"  2. Compare models: python scripts/compare_models.py")
        print("=" * 80)
        
    except KeyboardInterrupt:
        print("\n\n✗ Training interrupted by user")
        print("Partial results may have been saved.")
    except Exception as e:
        print(f"\n\n✗ Training failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()