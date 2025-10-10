#!/usr/bin/env python3
"""
Model Evaluation Script for EfficientNet-based U-Net

Loads a trained model and evaluates it on the test set.
Can optionally save predictions and generate visualizations.

Usage:
    python scripts/evaluate.py --uid Kfold4 --model_type full
    python scripts/evaluate.py --uid abc123_fold1 --visualize --save_predictions
"""
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from glob import glob

# Import project modules
from config.config import *
from models.efficientnet_unet import EfficientNetB2UNetAttention, EfficientNetB2UNetLight
from data.dataset import HyalinosisDataset
from evaluation.evaluator import ModelEvaluator
from utils.helpers import print_device_info


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate trained EfficientNet-based U-Net model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model arguments
    parser.add_argument(
        '--uid',
        required=True,
        help="Model UID or name (e.g., 'Kfold4', 'abc123ef_fold1')"
    )
    parser.add_argument(
        '--model_type',
        type=str,
        default='full',
        choices=['full', 'light'],
        help="Model variant: 'full' or 'light'"
    )
    
    # Evaluation arguments
    parser.add_argument(
        '--save_predictions',
        action='store_true',
        help="Save prediction masks to disk"
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help="Generate overlay visualizations (image + GT + prediction)"
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=THRESHOLD,
        help="Threshold for binary predictions"
    )
    
    # Path arguments
    parser.add_argument(
        '--dataset_path',
        type=str,
        default=str(DATASET_DIR),
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        default=str(CHECKPOINT_DIR),
        help='Path to checkpoints directory'
    )
    parser.add_argument(
        '--results_path',
        type=str,
        default=str(RESULTS_DIR),
        help='Path to save results'
    )
    parser.add_argument(
        '--predictions_path',
        type=str,
        default=str(PREDICTIONS_DIR),
        help='Path to save predictions'
    )
    parser.add_argument(
        '--visualizations_path',
        type=str,
        default=str(VISUALIZATIONS_DIR),
        help='Path to save visualizations'
    )
    
    # Compute arguments
    parser.add_argument(
        '--num_workers',
        type=int,
        default=VISUALIZATION['num_workers'],
        help='Number of workers for visualization generation'
    )
    
    return parser.parse_args()


def load_model(model_type, uid, checkpoint_path, device):
    """
    Load trained model from checkpoint.
    
    Args:
        model_type: 'full' or 'light'
        uid: Model UID
        checkpoint_path: Path to checkpoints directory
        device: Device to load model on
    
    Returns:
        tuple: (model, epoch, metrics)
    """
    print("\n" + "=" * 80)
    print("LOADING MODEL")
    print("=" * 80)
    
    # Initialize model
    if model_type == 'full':
        model = EfficientNetB2UNetAttention(num_classes=1).to(device)
        print("Model architecture: EfficientNetB2-UNet with FULL attention")
    else:
        model = EfficientNetB2UNetLight(num_classes=1).to(device)
        print("Model architecture: EfficientNetB2-UNet LIGHT version")
    
    # Build model name
    model_name = f"{model.__class__.__name__}{uid}"
    print(f"Model name: {model_name}")
    
    # Find best dice checkpoint
    checkpoint_dir = Path(checkpoint_path) / model_name
    if not checkpoint_dir.exists():
        raise ValueError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    checkpoints = list(checkpoint_dir.glob('*best_dice*.pth'))
    if not checkpoints:
        raise ValueError(f"No 'best_dice' checkpoint found in {checkpoint_dir}")
    
    checkpoint_file = checkpoints[0]
    print(f"Loading checkpoint: {checkpoint_file.name}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_file, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    epoch = checkpoint['epoch']
    metrics = checkpoint.get('metrics', {})
    
    # Print checkpoint info
    print(f"\n✓ Loaded checkpoint from epoch {epoch}")
    if metrics:
        train_metrics = metrics.get('train', {})
        val_metrics = metrics.get('val', {})
        
        if train_metrics:
            print(f"\nTraining metrics (epoch {epoch}):")
            print(f"  Loss: {train_metrics.get('loss', 0):.4f}")
            print(f"  Dice: {train_metrics.get('dice', 0):.4f}")
            print(f"  Accuracy: {train_metrics.get('accuracy', 0):.2f}%")
        
        if val_metrics:
            print(f"\nValidation metrics (epoch {epoch}):")
            print(f"  Loss: {val_metrics.get('loss', 0):.4f}")
            print(f"  Dice: {val_metrics.get('dice', 0):.4f}")
            print(f"  Accuracy: {val_metrics.get('accuracy', 0):.2f}%")
        
        if 'val_dice' in metrics:
            print(f"\nBest validation Dice: {metrics['val_dice']:.4f}")
    
    print("=" * 80)
    
    return model, epoch, metrics


def main():
    """Main evaluation function."""
    # Parse arguments
    args = parse_arguments()
    
    # Print header
    print("\n" + "=" * 80)
    print("ARTERIOLAR HYALINOSIS SEGMENTATION - MODEL EVALUATION")
    print("=" * 80)
    print(f"\nModel UID: {args.uid}")
    print(f"Model type: {args.model_type}")
    print(f"Threshold: {args.threshold}")
    print(f"Save predictions: {args.save_predictions}")
    print(f"Generate visualizations: {args.visualize}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'=' * 80}")
    print_device_info()
    print("=" * 80)
    
    # Load test dataset
    print("\n" + "=" * 80)
    print("LOADING TEST DATASET")
    print("=" * 80)
    
    test_dataset_path = Path(args.dataset_path) / 'test'
    if not test_dataset_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_dataset_path}")
    
    test_dataset = HyalinosisDataset(str(test_dataset_path))
    print(f"✓ Test set size: {len(test_dataset)} images")
    print("=" * 80)
    
    # Load model
    try:
        model, epoch, checkpoint_metrics = load_model(
            args.model_type,
            args.uid,
            args.checkpoint_path,
            device
        )
    except Exception as e:
        print(f"\n✗ Error loading model: {e}")
        print("\nPlease check:")
        print("  1. The UID is correct")
        print("  2. The model type matches the trained model")
        print("  3. The checkpoint directory exists and contains checkpoints")
        return
    
    # Initialize evaluator
    print("\n" + "=" * 80)
    print("INITIALIZING EVALUATOR")
    print("=" * 80)
    
    evaluator = ModelEvaluator(
        model=model,
        device=device,
        threshold=args.threshold
    )
    print("✓ Evaluator initialized")
    print("=" * 80)
    
    # Evaluate on test set
    print("\n" + "=" * 80)
    print("EVALUATING ON TEST SET")
    print("=" * 80)
    
    try:
        results = evaluator.evaluate(
            dataset=test_dataset,
            save_predictions=args.save_predictions,
            save_dir=Path(args.predictions_path) if args.save_predictions else None,
            set_type='test'
        )
        
        # Print results
        evaluator.print_results(results)
        
        # Save results to CSV
        model_name = f"{model.__class__.__name__}{args.uid}"
        results_csv = Path(args.results_path) / f"{model_name}_test_epoch{epoch}_results.csv"
        results_csv.parent.mkdir(parents=True, exist_ok=True)
        evaluator.save_results(results, results_csv)
        
    except Exception as e:
        print(f"\n✗ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Generate visualizations if requested
    if args.visualize:
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)
        
        try:
            vis_path = Path(args.visualizations_path) / f"visualizations_{model_name}"
            vis_path.mkdir(parents=True, exist_ok=True)
            
            evaluator.create_visualizations(
                dataset=test_dataset,
                save_dir=vis_path,
                num_workers=args.num_workers
            )
            
            print(f"\n✓ Visualizations saved to: {vis_path}")
            
        except Exception as e:
            print(f"\n✗ Error generating visualizations: {e}")
            import traceback
            traceback.print_exc()
    
    # Final summary
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    
    summary = results['summary']
    print(f"\nTest Set Performance:")
    print(f"  Dice Score:  {summary['dice_mean']:.4f} ± {summary['dice_std']:.4f}")
    print(f"  IoU:         {summary['iou_mean']:.4f} ± {summary['iou_std']:.4f}")
    print(f"  Accuracy:    {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}")
    print(f"  Specificity: {summary['specificity_mean']:.4f} ± {summary['specificity_std']:.4f}")
    
    print(f"\nResults saved to: {results_csv}")
    if args.save_predictions:
        print(f"Predictions saved to: {results['save_dir']}")
    if args.visualize:
        print(f"Visualizations saved to: {vis_path}")
    
    print("=" * 80)

if __name__ == "__main__":
    main()