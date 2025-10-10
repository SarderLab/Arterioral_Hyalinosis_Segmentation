"""
Helper Utilities for Hyalinosis Segmentation.

This module provides general helper functions for:
- Random seed setting
- Checkpoint management
- Model utilities
- Directory operations
- System information
"""
import os
import random
import numpy as np
import torch
import shutil
from pathlib import Path

# ============================================================================
# RANDOM SEED
# ============================================================================

def set_random_seed(seed=42):
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value (default: 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For deterministic behavior (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"✓ Random seed set to {seed}")

# ============================================================================
# CHECKPOINT MANAGEMENT
# ============================================================================

def save_checkpoint(epoch, model, optimizer, checkpoint_type, metrics, save_dir):
    """
    Save model checkpoint.
    
    Args:
        epoch: Current epoch number
        model: PyTorch model
        optimizer: Optimizer
        checkpoint_type: Type of checkpoint ('best_dice', 'best_loss', 'latest', etc.)
        metrics: Dictionary of metrics
        save_dir: Directory to save checkpoint
    """
    save_dir = Path(save_dir)
    model_name = f"{model.__class__.__name__}{getattr(model, 'uid', '')}"
    model_dir = save_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = model_dir / f"{checkpoint_type}_{epoch}.pth"
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"✓ Checkpoint saved: {checkpoint_path}")

def load_checkpoint(checkpoint_path, model, optimizer=None, device='cpu'):
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: PyTorch model
        optimizer: Optional optimizer to load state
        device: Device to load checkpoint on
    
    Returns:
        tuple: (model, optimizer, epoch, metrics)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})
    
    print(f"✓ Checkpoint loaded from epoch {epoch}")
    
    return model, optimizer, epoch, metrics

def find_best_checkpoint(checkpoint_dir, model_name, metric='dice'):
    """
    Find the best checkpoint based on a metric.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        model_name: Name of the model
        metric: Metric to use for selection ('dice', 'loss', etc.)
    
    Returns:
        Path: Path to best checkpoint, or None if not found
    """
    checkpoint_dir = Path(checkpoint_dir) / model_name
    
    if not checkpoint_dir.exists():
        print(f"Checkpoint directory not found: {checkpoint_dir}")
        return None
    
    # Look for best checkpoint
    pattern = f"best_{metric}_*.pth"
    checkpoints = list(checkpoint_dir.glob(pattern))
    
    if not checkpoints:
        print(f"No checkpoint found matching pattern: {pattern}")
        return None
    
    # Return the first (should only be one)
    return checkpoints[0]

def delete_old_checkpoints(checkpoint_dir, model_name, keep_best=True):
    """
    Delete old checkpoints, optionally keeping only the best.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        model_name: Name of the model
        keep_best: Whether to keep best checkpoints
    """
    checkpoint_dir = Path(checkpoint_dir) / model_name
    
    if not checkpoint_dir.exists():
        return
    
    for checkpoint_file in checkpoint_dir.glob('*.pth'):
        if keep_best and 'best' in checkpoint_file.name:
            continue
        checkpoint_file.unlink()
        print(f"Deleted: {checkpoint_file}")

# ============================================================================
# MODEL UTILITIES
# ============================================================================

def count_parameters(model, trainable_only=True):
    """
    Count the number of parameters in a model.
    
    Args:
        model: PyTorch model
        trainable_only: Count only trainable parameters (default: True)
    
    Returns:
        int: Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        return sum(p.numel() for p in model.parameters())

def print_model_summary(model, input_size=(3, 800, 800)):
    """
    Print a summary of the model.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (C, H, W)
    """
    print("=" * 80)
    print("MODEL SUMMARY")
    print("=" * 80)
    print(f"Model: {model.__class__.__name__}")
    
    if hasattr(model, 'uid'):
        print(f"UID: {model.uid}")
    
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)
    
    print(f"\nParameters:")
    print(f"  Total:      {total_params:,}")
    print(f"  Trainable:  {trainable_params:,}")
    print(f"  Frozen:     {total_params - trainable_params:,}")
    
    print(f"\nInput size: {input_size}")
    
    # Test forward pass
    try:
        device = next(model.parameters()).device
        x = torch.randn(1, *input_size).to(device)
        with torch.no_grad():
            output = model(x)
        print(f"Output size: {tuple(output.shape)}")
    except Exception as e:
        print(f"Could not test forward pass: {e}")
    
    print("=" * 80)

def freeze_layers(model, freeze_until_layer=None):
    """
    Freeze model layers up to a certain layer.
    
    Args:
        model: PyTorch model
        freeze_until_layer: Layer name to freeze until (None = freeze all)
    """
    freeze_all = freeze_until_layer is None
    found_layer = False
    
    for name, param in model.named_parameters():
        if freeze_all:
            param.requires_grad = False
        elif freeze_until_layer in name:
            found_layer = True
            param.requires_grad = False
        elif not found_layer:
            param.requires_grad = False
    
    frozen = sum(1 for p in model.parameters() if not p.requires_grad)
    total = sum(1 for p in model.parameters())
    
    print(f"✓ Frozen {frozen}/{total} parameter groups")

def unfreeze_all_layers(model):
    """
    Unfreeze all model layers.
    
    Args:
        model: PyTorch model
    """
    for param in model.parameters():
        param.requires_grad = True
    
    print("✓ All layers unfrozen")

# ============================================================================
# DIRECTORY OPERATIONS
# ============================================================================

def create_dir(path):
    """
    Create directory if it doesn't exist.
    
    Args:
        path: Directory path
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

def clear_directory(path, pattern='*'):
    """
    Clear all files in a directory matching a pattern.
    
    Args:
        path: Directory path
        pattern: File pattern to match (default: '*' for all files)
    """
    path = Path(path)
    
    if not path.exists():
        return
    
    for file in path.glob(pattern):
        if file.is_file():
            file.unlink()
        elif file.is_dir():
            shutil.rmtree(file)
    
    print(f"✓ Cleared directory: {path}")

def copy_files(src_files, dst_dir):
    """
    Copy multiple files to a destination directory.
    
    Args:
        src_files: List of source file paths
        dst_dir: Destination directory
    """
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    for src in src_files:
        src = Path(src)
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
    
    print(f"✓ Copied {len(src_files)} files to {dst_dir}")

# ============================================================================
# SYSTEM INFORMATION
# ============================================================================

def get_device_info():
    """
    Get information about available computing devices.
    
    Returns:
        dict: Device information
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }
    
    if torch.cuda.is_available():
        info['cuda_version'] = torch.version.cuda
        info['device_name'] = torch.cuda.get_device_name(0)
        info['device_memory'] = torch.cuda.get_device_properties(0).total_memory / 1e9  # GB
        info['device_capability'] = torch.cuda.get_device_capability(0)
    
    return info

def print_device_info():
    """Print device information in a formatted way."""
    info = get_device_info()
    
    print("=" * 80)
    print("DEVICE INFORMATION")
    print("=" * 80)
    print(f"CUDA Available: {info['cuda_available']}")
    
    if info['cuda_available']:
        print(f"CUDA Version: {info['cuda_version']}")
        print(f"Device Count: {info['cuda_device_count']}")
        print(f"Device Name: {info['device_name']}")
        print(f"Device Memory: {info['device_memory']:.2f} GB")
        print(f"Compute Capability: {info['device_capability']}")
    else:
        print("Running on CPU")
    
    print(f"\nCurrent Device: {info['current_device']}")
    print("=" * 80)

def get_memory_usage():
    """
    Get current GPU memory usage.
    
    Returns:
        dict: Memory usage information (in MB)
    """
    if not torch.cuda.is_available():
        return {'error': 'CUDA not available'}
    
    return {
        'allocated': torch.cuda.memory_allocated() / 1e6,
        'reserved': torch.cuda.memory_reserved() / 1e6,
        'max_allocated': torch.cuda.max_memory_allocated() / 1e6,
        'max_reserved': torch.cuda.max_memory_reserved() / 1e6,
    }

def print_memory_usage():
    """Print GPU memory usage."""
    usage = get_memory_usage()
    
    if 'error' in usage:
        print(usage['error'])
        return
    
    print("\nGPU Memory Usage:")
    print(f"  Allocated:     {usage['allocated']:.2f} MB")
    print(f"  Reserved:      {usage['reserved']:.2f} MB")
    print(f"  Max Allocated: {usage['max_allocated']:.2f} MB")
    print(f"  Max Reserved:  {usage['max_reserved']:.2f} MB")


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("✓ GPU memory cache cleared")

# ============================================================================
# TIME UTILITIES
# ============================================================================

def format_time(seconds):
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        str: Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


class Timer:
    """
    Simple timer for measuring execution time.
    """
    
    def __init__(self, name="Operation"):
        self.name = name
        self.start_time = None
    
    def __enter__(self):
        import time
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        import time
        elapsed = time.time() - self.start_time
        print(f"{self.name} took {format_time(elapsed)}")

# ============================================================================
# FILE UTILITIES
# ============================================================================

def get_file_size(file_path):
    """
    Get file size in human-readable format.
    
    Args:
        file_path: Path to file
    
    Returns:
        str: File size (e.g., "1.5 MB")
    """
    size_bytes = Path(file_path).stat().st_size
    
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    
    return f"{size_bytes:.2f} PB"

def count_files(directory, pattern='*'):
    """
    Count files in a directory matching a pattern.
    
    Args:
        directory: Directory path
        pattern: File pattern (default: '*')
    
    Returns:
        int: Number of files
    """
    directory = Path(directory)
    if not directory.exists():
        return 0
    
    return len(list(directory.glob(pattern)))

def get_directory_size(directory):
    """
    Get total size of a directory.
    
    Args:
        directory: Directory path
    
    Returns:
        str: Directory size in human-readable format
    """
    total_size = 0
    directory = Path(directory)
    
    if not directory.exists():
        return "0 B"
    
    for file in directory.rglob('*'):
        if file.is_file():
            total_size += file.stat().st_size
    
    # Convert to human-readable
    size = total_size
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    
    return f"{size:.2f} PB"

# ============================================================================
# CONFIGURATION UTILITIES
# ============================================================================

def save_config(config_dict, save_path):
    """
    Save configuration dictionary to JSON file.
    
    Args:
        config_dict: Configuration dictionary
        save_path: Path to save JSON file
    """
    import json
    
    # Convert Path objects to strings
    config_copy = {}
    for key, value in config_dict.items():
        if isinstance(value, Path):
            config_copy[key] = str(value)
        else:
            config_copy[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(config_copy, f, indent=4)
    
    print(f"✓ Configuration saved to: {save_path}")

def load_config(config_path):
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to JSON file
    
    Returns:
        dict: Configuration dictionary
    """
    import json
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    print(f"✓ Configuration loaded from: {config_path}")
    return config

# ============================================================================
# LOGGING UTILITIES
# ============================================================================

def setup_logging(log_file=None, level='INFO'):
    """
    Setup logging configuration.
    
    Args:
        log_file: Optional path to log file
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
    """
    import logging
    
    # Configure logging
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level),
        format=log_format,
        datefmt=date_format,
        handlers=handlers
    )
    
    print(f"✓ Logging configured (level: {level})")
    if log_file:
        print(f"  Log file: {log_file}")

# ============================================================================
# ARGUMENT PARSING UTILITIES
# ============================================================================

def str2bool(v):
    """
    Convert string to boolean for argparse.
    
    Args:
        v: String value
    
    Returns:
        bool: Boolean value
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise ValueError('Boolean value expected.')

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Helper Utilities Module")
    print("=" * 80)
    
    # Test random seed
    print("\nTesting random seed...")
    set_random_seed(42)
    
    # Test device info
    print("\nTesting device info...")
    print_device_info()
    
    # Test memory usage
    if torch.cuda.is_available():
        print("\nTesting memory usage...")
        print_memory_usage()
    
    # Test timer
    print("\nTesting timer...")
    import time
    with Timer("Sleep test"):
        time.sleep(2)
    
    # Test time formatting
    print("\nTesting time formatting...")
    print(f"3665 seconds = {format_time(3665)}")
    print(f"125 seconds = {format_time(125)}")
    print(f"45 seconds = {format_time(45)}")
    
    # Test model utilities (create dummy model)
    print("\nTesting model utilities...")
    dummy_model = torch.nn.Sequential(
        torch.nn.Linear(10, 50),
        torch.nn.ReLU(),
        torch.nn.Linear(50, 1)
    )
    print(f"Model parameters: {count_parameters(dummy_model):,}")
    
    print("\n✓ All tests completed successfully!")