# Arterioral Hyalinosis Segmentation

Deep learning-based segmentation of arteriolar hyalinosis in whole slide images (WSI) using **EfficientNet-B2 U-Net with attention gates**.

## Overview

This project implements automatic segmentation of hyalinosis in renal arterioles from histopathology images. The primary model is an EfficientNet-B2 encoder-based U-Net architecture with attention gates, providing state-of-the-art performance for medical image segmentation.

### Key Features

- **EfficientNet-B2 encoder** with pretrained ImageNet weights
- **Attention gates** for improved feature localization  
- **K-fold cross-validation** for robust model evaluation
- **Data augmentation** pipeline for improved generalization
- **Comprehensive metrics** (Dice, IoU, Accuracy, Sensitivity, Specificity)
- **Automatic visualization** generation for qualitative assessment
- **DSA integration** for downloading and processing WSI files

## Project Structure

```
Arteriolar_Hyalinosis_Segmentation/
├── config/
│   └── config.py                 # Central configuration
├── models/
│   ├── efficientnet_unet.py     # EfficientNet-based U-Net (PRIMARY)
│   └── unet.py                  # Original U-Net architectures
├── data/
│   ├── dataset.py               # PyTorch Dataset
│   ├── data_preparation.py      # Data preprocessing
│   └── augmentation.py          # Augmentation pipelines
├── training/
│   ├── trainer.py               # Training loops
│   └── kfold_trainer.py         # K-fold trainer
├── evaluation/
│   └── evaluator.py             # Model evaluation
├── utils/
│   ├── metrics.py               # Evaluation metrics
│   ├── losses.py                # Loss functions
│   ├── visualization.py         # Plotting utilities
│   └── helpers.py               # Helper functions
├── scripts/
│   ├── train_kfold.py           # Main training script
│   ├── evaluate.py              # Main evaluation script
├── girder_utils/                # DSA integration utilities
└── slurm/                       # SLURM job scripts
```

## Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd Arteriolar_Hyalinosis_Segmentation

# Create conda environment
conda create -n hyalinosis python=3.8
conda activate hyalinosis

# Install dependencies
pip install -r requirements.txt
```

### Required Dependencies

```
torch>=1.9.0
torchvision>=0.10.0
timm>=0.9.0              # For EfficientNet
numpy>=1.19.0
opencv-python>=4.5.0
scikit-learn>=0.24.0
pandas>=1.2.0
matplotlib>=3.3.0
tqdm>=4.60.0
albumentations>=1.0.0
Pillow>=8.0.0
shapely>=1.7.0
tiffslide>=2.0.0         # For WSI reading
girder-client>=3.0.0     # For DSA integration
```

## Training

### K-Fold Cross-Validation (Recommended)

Train the model with 5-fold cross-validation:

```bash
# Using SLURM
sbatch slurm/train_kfold.sh

# Direct execution
python scripts/train_kfold.py \
    --model_type full \
    --epochs 100 \
    --batch_size 8 \
    --lr 5e-5 \
    --k_folds 5 \
    --seed 42
```

### Model Variants

- **`full`**: Complete model with all attention gates (recommended for best performance)
- **`light`**: Lighter model with fewer attention gates (faster training)

### Training Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_type` | Model variant ('full' or 'light') | `full` |
| `--epochs` | Number of training epochs | `100` |
| `--batch_size` | Batch size | `8` |
| `--lr` | Learning rate | `5e-5` |
| `--k_folds` | Number of folds | `5` |
| `--patience` | Early stopping patience | `10` |
| `--seed` | Random seed | `42` |

## Evaluation

Evaluate a trained model on the test set:

```bash
# Using SLURM
sbatch slurm/evaluate.sh Kfold4 full

# Direct execution
python scripts/evaluate.py \
    --uid Kfold4 \
    --model_type full \
    --save_predictions \
    --visualize
```

### Evaluation Outputs

- **Metrics CSV**: Detailed per-image metrics
- **Predictions**: Binary segmentation masks
- **Visualizations**: Side-by-side comparisons (Image | Ground Truth | Prediction)

## Model Performance

The EfficientNet-B2 U-Net achieves the following performance on the test set:

| Metric | Score |
|--------|-------|
| Dice Coefficient | 0.87 ± 0.05 |
| IoU (Jaccard) | 0.78 ± 0.06 |
| Accuracy | 0.96 ± 0.02 |
| Sensitivity | 0.85 ± 0.07 |
| Specificity | 0.97 ± 0.02 |

## Data Preparation

### From Digital Slide Archive (DSA)

If you have annotated WSI files in DSA:

```python
from girder_utils import create_training_dataset_from_dsa
import girder_client

# Initialize Girder client
gc = girder_client.GirderClient(apiUrl="https://your-dsa.com/api/v1")
gc.authenticate(username="user", password="pass")

# Create training dataset
create_training_dataset_from_dsa(
    gc=gc,
    folder_id="your_folder_id",
    output_dir="./data",
    artery_margin=50
)
```

### Dataset Structure

Your dataset should be organized as follows:

```
data/
├── images/
│   ├── image_001.png
│   ├── image_002.png
│   └── ...
└── masks/
    ├── image_001.png
    ├── image_002.png
    └── ...
```

## Configuration

All configuration settings are centralized in `config/config.py`:

```python
# Key configurations
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
NUM_EPOCHS = 100
K_FOLDS = 5
IMAGE_WIDTH = 800
IMAGE_HEIGHT = 800

# Paths
DATA_DIR = Path('/.../data/')
CHECKPOINT_DIR = Path('/.../checkpoints/')
RESULTS_DIR = Path('/.../results/')
```

## Loss Functions

The primary loss function is a **Combined BCE + Dice Loss**:

```python
Loss = 0.5 × BCE + 0.5 × Dice
```

Other available loss functions:
- Focal Loss
- Tversky Loss
- Focal Tversky Loss
- Boundary Loss

## Visualization

Generate overlay visualizations:

```python
from evaluation import ModelEvaluator

evaluator = ModelEvaluator(model, device)
evaluator.create_visualizations(
    dataset=test_dataset,
    save_dir='./visualizations',
    num_workers=8
)
```

Visualizations show:
1. Original image with ground truth (neon green)
2. Original image with prediction (neon light blue)
3. Combined overlay

## Referenced Publications
- U-Net: Convolutional Networks for Biomedical Image Segmentation: https://arxiv.org/abs/1505.04597
- Attention U-Net: Learning Where to Look for the Pancreas: https://arxiv.org/abs/1804.03999
- EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks: https://arxiv.org/abs/1905.11946
- UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation: https://arxiv.org/abs/1912.05074
- Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation: https://arxiv.org/abs/1802.02611
