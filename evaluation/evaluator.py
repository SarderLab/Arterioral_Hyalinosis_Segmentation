"""
Model Evaluation for Hyalinosis Segmentation.

This module provides comprehensive evaluation functionality including:
- Metrics computation (Dice, IoU, accuracy, etc.)
- Prediction generation and saving
- Visualization creation
- Results reporting
"""
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import cv2
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# ============================================================================
# MODEL EVALUATOR CLASS
# ============================================================================

class ModelEvaluator:
    """
    Comprehensive model evaluator for segmentation tasks.
    
    This class handles:
    - Model evaluation on test/validation sets
    - Metric computation
    - Prediction saving
    - Visualization generation
    
    Args:
        model: Trained PyTorch model
        device: Device to run evaluation on
        threshold: Threshold for binary predictions (default: 0.5)

    """
    
    def __init__(self, model, device, threshold=0.5):
        self.model = model
        self.device = device
        self.threshold = threshold
        self.model.eval()
    
    def calculate_metrics(self, mask, prediction):
        """
        Calculate all segmentation metrics for a single image.
        
        Args:
            mask: Ground truth mask (binary)
            prediction: Predicted mask (binary)
        
        Returns:
            dict: Dictionary containing all metrics
        """
        # Flatten
        mask_flat = mask.flatten()
        pred_flat = prediction.flatten()
        
        # Confusion matrix elements
        tp = np.sum((pred_flat == 1) & (mask_flat == 1))
        tn = np.sum((pred_flat == 0) & (mask_flat == 0))
        fp = np.sum((pred_flat == 1) & (mask_flat == 0))
        fn = np.sum((pred_flat == 0) & (mask_flat == 1))
        
        # Calculate metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-7)
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        specificity = tn / (tn + fp + 1e-7)
        sensitivity = recall  # Same as recall
        
        # Dice coefficient
        dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
        
        # IoU (Jaccard)
        iou = tp / (tp + fp + fn + 1e-7)
        
        # F1 score
        f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'sensitivity': sensitivity,
            'dice': dice,
            'iou': iou,
            'f1': f1,
        }
    
    def predict_single(self, image):
        """
        Generate prediction for a single image.
        
        Args:
            image: Input image tensor [1, 3, H, W] or [3, H, W]
        
        Returns:
            tuple: (prediction, probabilities)
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        with torch.no_grad():
            logits = self.model(image)
            probs = torch.sigmoid(logits)
            prediction = (probs > self.threshold).long()
        
        return prediction.squeeze().cpu().numpy(), probs.squeeze().cpu().numpy()
    
    def evaluate(self, dataset, save_predictions=False, save_dir=None, set_type='test'):
        """
        Evaluate model on a dataset.
        
        Args:
            dataset: PyTorch dataset
            save_predictions: Whether to save prediction masks
            save_dir: Directory to save predictions
            set_type: Type of dataset ('train', 'val', 'test')
        
        Returns:
            dict: Evaluation results including per-image and average metrics
        """
        print(f"\nEvaluating on {set_type} set ({len(dataset)} images)...")
        
        # Storage for results
        results = []
        inference_times = []
        
        # Create save directory if needed
        if save_predictions and save_dir:
            save_dir = Path(save_dir) / f"{set_type}_{self.model._get_name() if hasattr(self.model, '_get_name') else 'model'}"
            save_dir.mkdir(parents=True, exist_ok=True)
        
        # Evaluate each image
        for idx in tqdm(range(len(dataset)), desc=f"Evaluating {set_type}"):
            # Get data
            image, mask, name = dataset[idx]
            
            # Move to device
            image_tensor = image.unsqueeze(0).to(self.device).float()
            mask_np = mask.squeeze().cpu().numpy()
            
            # Predict with timing
            start_time = time.time()
            prediction, probs = self.predict_single(image_tensor)
            inference_time = time.time() - start_time
            inference_times.append(inference_time)
            
            # Calculate metrics
            metrics = self.calculate_metrics(mask_np, prediction)
            
            # Save prediction if requested
            if save_predictions and save_dir:
                pred_path = save_dir / name
                pred_uint8 = (prediction * 255).astype(np.uint8)
                cv2.imwrite(str(pred_path), pred_uint8)
            
            # Store results
            result = {
                'name': name,
                'inference_time': inference_time,
                **metrics
            }
            results.append(result)
        
        # Calculate summary statistics
        summary = self._calculate_summary(results, inference_times)
        
        return {
            'per_image': results,
            'summary': summary,
            'save_dir': str(save_dir) if save_dir else None
        }
    
    def _calculate_summary(self, results, inference_times):
        """Calculate summary statistics from results."""
        # Extract metric values (exclude zero values)
        valid_results = [r for r in results if r['dice'] > 0]
        
        if not valid_results:
            print("Warning: No valid results found!")
            return {}
        
        metrics = ['accuracy', 'precision', 'recall', 'specificity', 
                  'sensitivity', 'dice', 'iou', 'f1']
        
        summary = {}
        for metric in metrics:
            values = [r[metric] for r in valid_results]
            summary[f'{metric}_mean'] = np.mean(values)
            summary[f'{metric}_std'] = np.std(values)
            summary[f'{metric}_min'] = np.min(values)
            summary[f'{metric}_max'] = np.max(values)
        
        # Inference time statistics
        summary['inference_time_mean'] = np.mean(inference_times)
        summary['inference_time_std'] = np.std(inference_times)
        summary['inference_time_total'] = np.sum(inference_times)
        
        # Sample counts
        summary['num_samples'] = len(results)
        summary['num_valid_samples'] = len(valid_results)
        
        return summary
    
    def print_results(self, results):
        """
        Print evaluation results in a formatted way.
        
        Args:
            results: Results dictionary from evaluate()
        """
        summary = results['summary']
        
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS")
        print("=" * 80)
        
        print(f"\nDataset:")
        print(f"  Total samples: {summary['num_samples']}")
        print(f"  Valid samples: {summary['num_valid_samples']}")
        
        print(f"\nSegmentation Metrics (Mean ± Std):")
        print(f"  Accuracy:    {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}")
        print(f"  Precision:   {summary['precision_mean']:.4f} ± {summary['precision_std']:.4f}")
        print(f"  Recall:      {summary['recall_mean']:.4f} ± {summary['recall_std']:.4f}")
        print(f"  Specificity: {summary['specificity_mean']:.4f} ± {summary['specificity_std']:.4f}")
        print(f"  Dice Score:  {summary['dice_mean']:.4f} ± {summary['dice_std']:.4f}")
        print(f"  IoU:         {summary['iou_mean']:.4f} ± {summary['iou_std']:.4f}")
        print(f"  F1 Score:    {summary['f1_mean']:.4f} ± {summary['f1_std']:.4f}")
        
        print(f"\nInference Time:")
        print(f"  Average: {summary['inference_time_mean']:.4f}s per image")
        print(f"  Total:   {summary['inference_time_total']:.2f}s for {summary['num_samples']} images")
        
        if results['save_dir']:
            print(f"\nPredictions saved to: {results['save_dir']}")
        
        print("=" * 80)
    
    def save_results(self, results, save_path):
        """
        Save per-image results to CSV.
        
        Args:
            results: Results dictionary from evaluate()
            save_path: Path to save CSV file
        """
        df = pd.DataFrame(results['per_image'])
        df.to_csv(save_path, index=False)
        print(f"✓ Detailed results saved to: {save_path}")
    
    def create_visualizations(self, dataset, save_dir, num_workers=8):
        """
        Create overlay visualizations for all images in dataset.
        
        Args:
            dataset: PyTorch dataset
            save_dir: Directory to save visualizations
            num_workers: Number of parallel workers
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerating visualizations for {len(dataset)} images...")
        
        # First pass: Generate all predictions
        all_data = []
        with torch.no_grad():
            for idx in tqdm(range(len(dataset)), desc="Generating predictions"):
                image, mask, name = dataset[idx]
                
                # Predict
                image_tensor = image.unsqueeze(0).to(self.device).float()
                prediction, _ = self.predict_single(image_tensor)
                
                all_data.append((
                    image.cpu(),
                    mask.cpu(),
                    prediction,
                    save_dir,
                    name
                ))
        
        # Second pass: Save visualizations in parallel
        print("Saving visualizations...")
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            list(tqdm(
                executor.map(self._save_single_visualization, all_data),
                total=len(all_data),
                desc="Saving images"
            ))
        
        print(f"✓ Visualizations saved to: {save_dir}")
    
    def _save_single_visualization(self, args):
        """Helper function for parallel visualization saving."""
        image, mask, prediction, save_dir, name = args
        return create_overlay_visualization(image, mask, prediction, save_dir, name)


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_overlay_visualization(image, mask, prediction, save_path, image_name):
    """
    Create visualization with 3 panels:
    1. Original image with ground truth mask (neon green)
    2. Original image with prediction (neon light blue)
    3. Original image with both masks overlaid
    
    Args:
        image: Image tensor [3, H, W]
        mask: Ground truth mask tensor [1, H, W] or [H, W]
        prediction: Prediction array [H, W]
        save_path: Directory to save visualization
        image_name: Name of the image file
    
    Returns:
        str: Path to saved visualization
    """
    # Convert to numpy
    if torch.is_tensor(image):
        image = image.cpu().numpy()
    if torch.is_tensor(mask):
        mask = mask.cpu().numpy()
    if torch.is_tensor(prediction):
        prediction = prediction.cpu().numpy()
    
    # Handle image format (C, H, W) -> (H, W, C)
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    
    # Normalize image to 0-255
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    
    # Ensure RGB
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[-1] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Squeeze mask dimensions
    if mask.ndim > 2:
        mask = mask.squeeze()
    if prediction.ndim > 2:
        prediction = prediction.squeeze()
    
    # Convert masks to binary
    mask_binary = (mask > 0.5).astype(np.uint8)
    pred_binary = (prediction > 0.5).astype(np.uint8)
    
    # Define colors (BGR format for OpenCV)
    GT_COLOR = (20, 255, 57)      # Neon green
    PRED_COLOR = (255, 255, 77)   # Neon light blue
    ALPHA = 0.4
    
    # Create three panels
    panel1 = image.copy().astype(np.float32)
    panel2 = image.copy().astype(np.float32)
    panel3 = image.copy().astype(np.float32)
    
    # Panel 1: Ground truth
    overlay1 = image.copy().astype(np.float32)
    overlay1[mask_binary == 1] = GT_COLOR
    panel1 = cv2.addWeighted(panel1, 1 - ALPHA, overlay1, ALPHA, 0)
    panel1 = panel1.astype(np.uint8)
    
    # Add contour
    mask_contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel1, mask_contours, -1, GT_COLOR, 2)
    
    # Panel 2: Prediction
    overlay2 = image.copy().astype(np.float32)
    overlay2[pred_binary == 1] = PRED_COLOR
    panel2 = cv2.addWeighted(panel2, 1 - ALPHA, overlay2, ALPHA, 0)
    panel2 = panel2.astype(np.uint8)
    
    # Add contour
    pred_contours, _ = cv2.findContours(pred_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel2, pred_contours, -1, PRED_COLOR, 2)
    
    # Panel 3: Both overlays
    overlay3 = image.copy().astype(np.float32)
    overlay3[mask_binary == 1] = GT_COLOR
    overlay3[pred_binary == 1] = PRED_COLOR
    panel3 = cv2.addWeighted(panel3, 1 - ALPHA, overlay3, ALPHA, 0)
    panel3 = panel3.astype(np.uint8)
    
    # Add both contours
    cv2.drawContours(panel3, mask_contours, -1, GT_COLOR, 2)
    cv2.drawContours(panel3, pred_contours, -1, PRED_COLOR, 2)
    
    # Add text labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel1, 'Ground Truth', (10, 30), font, 1, GT_COLOR, 2)
    cv2.putText(panel2, 'Prediction', (10, 30), font, 1, PRED_COLOR, 2)
    cv2.putText(panel3, 'Overlay (Green=GT, Blue=Pred)', (10, 30), font, 0.8, (255, 255, 255), 2)
    
    # Concatenate horizontally
    combined = np.hstack([panel1, panel2, panel3])
    
    # Save
    output_path = Path(save_path) / f'{Path(image_name).stem}_comparison.png'
    cv2.imwrite(str(output_path), combined)
    
    return str(output_path)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_model_checkpoint(model, checkpoint_path, device):
    """
    Load model weights from checkpoint.
    
    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        tuple: (model, checkpoint_dict)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, checkpoint


def evaluate_model(model, dataset, device, threshold=0.5, save_predictions=False,
                  save_dir=None, set_type='test'):
    """
    Quick evaluation function (wrapper around ModelEvaluator).
    
    Args:
        model: Trained model
        dataset: Dataset to evaluate on
        device: Device to use
        threshold: Prediction threshold
        save_predictions: Whether to save predictions
        save_dir: Directory to save predictions
        set_type: Type of dataset
    
    Returns:
        dict: Evaluation results
    """
    evaluator = ModelEvaluator(model, device, threshold)
    results = evaluator.evaluate(dataset, save_predictions, save_dir, set_type)
    evaluator.print_results(results)
    return results


if __name__ == "__main__":
    print("Model Evaluator Module")
    print("=" * 80)
    print("\nThis module provides the ModelEvaluator class for model evaluation.")
    print("\nExample usage:")
    print("""
    from evaluation import ModelEvaluator
    
    evaluator = ModelEvaluator(model, device, threshold=0.5)
    results = evaluator.evaluate(test_dataset, save_predictions=True)
    evaluator.print_results(results)
    evaluator.save_results(results, 'results.csv')
    evaluator.create_visualizations(test_dataset, 'visualizations/')
    """)
    print("=" * 80)