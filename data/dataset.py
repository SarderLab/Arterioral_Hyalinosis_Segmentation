"""
PyTorch Dataset class for Arteriolar Hyalinosis Segmentation.

This module defines the HyalinosisDataset class which loads images and masks
for training, validation, and testing.
"""
import os
import cv2
import numpy as np
import uuid
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from pathlib import Path

class HyalinosisDataset(Dataset):
    """
    PyTorch Dataset for Hyalinosis Segmentation.
    
    Loads image-mask pairs from a directory structure:
        path/
        ├── images/
        │   ├── image_001.png
        │   ├── image_002.png
        │   └── ...
        └── masks/
            ├── image_001.png
            ├── image_002.png
            └── ...
    
    Features:
        - Automatically resizes images and masks to fixed dimensions
        - Normalizes images to [0, 1] range
        - Converts to PyTorch tensors
    
    Args:
        path: Path to dataset directory containing 'images' and 'masks' subdirectories
        width: Target width for resizing (default: 800)
        height: Target height for resizing (default: 800)
        transforms: Optional custom transforms to apply
    
    Returns:
        tuple: (image, mask, filename) where:
            - image: Tensor of shape [3, H, W]
            - mask: Tensor of shape [1, H, W]
            - filename: Name of the image file
    
    """
    
    # Default image dimensions
    DEFAULT_WIDTH = 800
    DEFAULT_HEIGHT = 800
    
    def __init__(self, path, width=None, height=None, transforms=None):
        """Initialize the dataset."""
        self.path = Path(path)
        self.width = width if width is not None else self.DEFAULT_WIDTH
        self.height = height if height is not None else self.DEFAULT_HEIGHT
        self.transforms = transforms
        self.uid = uuid.uuid4().hex[:8]  # Unique identifier
        
        # Paths to images and masks
        self.images_dir = self.path / 'images'
        self.masks_dir = self.path / 'masks'
        
        # Verify directories exist
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Masks directory not found: {self.masks_dir}")
        
        # Get sorted list of filenames
        self.image_files = sorted([f.name for f in self.images_dir.iterdir() 
                                   if f.suffix.lower() in ['.png', '.jpg', '.jpeg']])
        self.mask_files = sorted([f.name for f in self.masks_dir.iterdir() 
                                 if f.suffix.lower() in ['.png', '.jpg', '.jpeg']])
        
        # Verify matching files
        if len(self.image_files) != len(self.mask_files):
            raise ValueError(
                f"Mismatch between images and masks: "
                f"{len(self.image_files)} images vs {len(self.mask_files)} masks"
            )
        
        # Verify filenames match
        if self.image_files != self.mask_files:
            print("WARNING: Image and mask filenames don't match exactly!")
            print("This might cause incorrect pairing.")
        
        # Convert to tensor
        self.to_tensor = T.ToTensor()
        
        print(f"✓ Loaded dataset from {self.path}")
        print(f"  - Images: {len(self.image_files)}")
        print(f"  - Target size: {self.width}x{self.height}")
        print(f"  - Dataset UID: {self.uid}")
    
    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.image_files)
    
    def __getitem__(self, index):
        """
        Get a sample from the dataset.
        
        Args:
            index: Index of the sample to retrieve
        
        Returns:
            tuple: (image, mask, filename)
        """
        # Get filenames
        image_name = self.image_files[index]
        mask_name = self.mask_files[index]
        
        # Load image
        image_path = self.images_dir / image_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Resize image
        image = cv2.resize(
            image, 
            (self.width, self.height), 
            interpolation=cv2.INTER_AREA
        )
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Load mask
        mask_path = self.masks_dir / mask_name
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            raise ValueError(f"Failed to load mask: {mask_path}")
        
        # Resize mask
        mask = cv2.resize(
            mask, 
            (self.width, self.height), 
            interpolation=cv2.INTER_AREA
        )
        
        # Normalize to [0, 1]
        mask = mask.astype(np.float32) / 255.0
        
        # Apply custom transforms if provided
        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # Convert to tensors
        image = self.to_tensor(image)
        mask = self.to_tensor(mask)
        
        return image, mask, image_name
    
    def get_image_size(self):
        """
        Get the size of images in this dataset.
        
        Returns:
            tuple: (height, width)
        """
        return (self.height, self.width)
    
    def get_stats(self):
        """
        Get dataset statistics.
        
        Returns:
            dict: Statistics including count, size, and path
        """
        return {
            'num_samples': len(self),
            'image_size': (self.height, self.width),
            'path': str(self.path),
            'uid': self.uid,
            'images_dir': str(self.images_dir),
            'masks_dir': str(self.masks_dir)
        }
    
    def visualize_sample(self, index, save_path=None):
        """
        Visualize a sample from the dataset.
        
        Args:
            index: Index of the sample to visualize
            save_path: Optional path to save the visualization
        """
        import matplotlib.pyplot as plt
        
        image, mask, name = self[index]
        
        # Convert tensors to numpy for visualization
        image_np = image.permute(1, 2, 0).numpy()
        mask_np = mask.squeeze().numpy()
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Image
        axes[0].imshow(image_np)
        axes[0].set_title('Image')
        axes[0].axis('off')
        
        # Mask
        axes[1].imshow(mask_np, cmap='gray')
        axes[1].set_title('Ground Truth Mask')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(image_np)
        axes[2].imshow(mask_np, cmap='Reds', alpha=0.5)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.suptitle(f'Sample: {name}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_dataloader(dataset, batch_size=8, shuffle=True, num_workers=4, 
                     pin_memory=True, drop_last=False):
    """
    Create a PyTorch DataLoader for the dataset.
    
    Args:
        dataset: HyalinosisDataset instance
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        drop_last: Whether to drop the last incomplete batch
    
    Returns:
        torch.utils.data.DataLoader: DataLoader instance
    """
    from torch.utils.data import DataLoader
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )


def verify_dataset_integrity(dataset_path):
    """
    Verify that a dataset has matching images and masks.
    
    Args:
        dataset_path: Path to dataset directory
    
    Returns:
        bool: True if dataset is valid, False otherwise
    """
    dataset_path = Path(dataset_path)
    images_dir = dataset_path / 'images'
    masks_dir = dataset_path / 'masks'
    
    if not images_dir.exists():
        print(f"✗ Images directory not found: {images_dir}")
        return False
    
    if not masks_dir.exists():
        print(f"✗ Masks directory not found: {masks_dir}")
        return False
    
    image_files = sorted([f.name for f in images_dir.iterdir() 
                         if f.suffix.lower() in ['.png', '.jpg', '.jpeg']])
    mask_files = sorted([f.name for f in masks_dir.iterdir() 
                        if f.suffix.lower() in ['.png', '.jpg', '.jpeg']])
    
    if len(image_files) != len(mask_files):
        print(f"✗ Mismatch: {len(image_files)} images vs {len(mask_files)} masks")
        return False
    
    if image_files != mask_files:
        print("✗ Image and mask filenames don't match!")
        missing_masks = set(image_files) - set(mask_files)
        missing_images = set(mask_files) - set(image_files)
        if missing_masks:
            print(f"  Missing masks for: {list(missing_masks)[:5]}...")
        if missing_images:
            print(f"  Missing images for: {list(missing_images)[:5]}...")
        return False
    
    print(f"✓ Dataset integrity verified: {len(image_files)} image-mask pairs")
    return True


if __name__ == "__main__":
    # Test the dataset
    import sys
    
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        print("Usage: python dataset.py <path_to_dataset>")
        print("Using default test path...")
        dataset_path = "/orange/pinaki.sarder/durgasrit.dongla/Arteriolar_Hyalinosis_Segmentation/dataset/train"
    
    # Verify dataset
    print("\nVerifying dataset integrity...")
    verify_dataset_integrity(dataset_path)
    
    # Load dataset
    print("\nLoading dataset...")
    dataset = HyalinosisDataset(dataset_path)
    
    # Print stats
    print("\nDataset statistics:")
    stats = dataset.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test loading a sample
    if len(dataset) > 0:
        print("\nTesting sample loading...")
        image, mask, name = dataset[0]
        print(f"  Image shape: {image.shape}")
        print(f"  Mask shape: {mask.shape}")
        print(f"  Filename: {name}")
        print(f"  Image range: [{image.min():.3f}, {image.max():.3f}]")
        print(f"  Mask range: [{mask.min():.3f}, {mask.max():.3f}]")