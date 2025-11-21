"""
PyTorch Dataset class for Hyalinosis Segmentation
"""

import cv2
import os
import numpy as np
import uuid
from torchvision import transforms as T
from torch.utils.data import Dataset
from hyalseg.config import IMAGE_WIDTH, IMAGE_HEIGHT


class HyalinosisDataset(Dataset):
    """
    PyTorch Dataset for Hyalinosis Segmentation (Inference only).
    
    Loads cropped artery images for inference.
    
    Args:
        path: Path to images directory
        transforms: Optional transforms to apply
    """
    
    def __init__(self, path, transforms=None):
        self.uid = uuid.uuid4().hex[:8]
        self.image_dir = path
        self.transforms = transforms
        
        self.images = sorted(os.listdir(self.image_dir))
        self.totensor = T.ToTensor()
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        image_name = self.images[index]
        image_path = os.path.join(self.image_dir, image_name)
        
        # Load and preprocess image
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # ← ADD THIS LINE
        image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
        image = image / 255.0
        
        # Convert to tensor
        image = self.totensor(image)
        
        return image, image_name