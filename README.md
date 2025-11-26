# Hyalinosis Segmentation Plugin

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Automated deep learning plugin for segmenting arteriolar hyalinosis in renal histopathology whole slide images (WSI), integrated with Digital Slide Archive (DSA).

## Features

- **Automated Artery Detection**: Processes point and polygon annotations to identify regions of interest
- **Deep Learning Segmentation**: EfficientNet-B2 U-Net with attention gates for precise hyalinosis detection
- **Quantitative Analysis**: Calculates area, percentage, mean thickness, and confidence metrics
- **DSA Integration**: Seamless upload of predictions and annotations to Digital Slide Archive
- **Batch Processing**: Handles multiple arteries per slide with coordinate tracking

## Installation

### Requirements

- Python 3.9+
- CUDA-compatible GPU (recommended)
- Access to Digital Slide Archive instance

### Install from Source

```bash
git clone https://github.com/SarderLab/Arterioral_Hyalinosis_Segmentation.git
cd Arterioral_Hyalinosis_Segmentation
pip install -e .
```

### Dependencies

Core packages installed automatically:
- PyTorch & torchvision
- timm (EfficientNet backbone)
- OpenCV, scikit-image
- tiffslide (WSI reading)
- girder-client (DSA integration)
- albumentations (data augmentation)

## Quick Start

### 1. Prepare Annotations in DSA

Create two annotation layers on your WSI:
- **`Hyalinosis_Point`**: Point markers indicating where to analyze hyalinosis
- **`arteries/arterioles`**: Polygon boundaries of artery regions

### 2. Run Plugin via DSA Interface

```python
# Through DSA's Slicer CLI interface
Parameters:
  - Input Image: Your WSI
  - Model File: Path to trained .pth checkpoint
  - Artery Cropping Margin: 50 (default)
  - API URL: Your DSA instance URL
  - API Token: Your authentication token
```

### 3. Command Line Usage

```bash
python -m hyalseg.bin.HyalinosisSegmentation \
  --file_id <GIRDER_FILE_ID> \
  --model_file /path/to/model.pth \
  --artery_cropping_margin 50 \
  --api-url https://your-dsa-instance.org/api/v1 \
  --token YOUR_API_TOKEN
```

## Model Architecture

### EfficientNet-B2 U-Net with Attention Gates

```
Input (800×800×3)
    ↓
Encoder: EfficientNet-B2 (pretrained ImageNet)
    ├─ Stage 1: 16 channels
    ├─ Stage 2: 24 channels
    ├─ Stage 3: 48 channels
    ├─ Stage 4: 120 channels
    └─ Stage 5: 352 channels
    ↓
Bridge: 512 channels
    ↓
Decoder with Attention Gates
    ├─ Block 4: 256 channels (attention on 352ch skip)
    ├─ Block 3: 128 channels (attention on 120ch skip)
    ├─ Block 2: 64 channels (attention on 48ch skip)
    └─ Block 1: 32 channels (attention on 24ch skip)
    ↓
Output: Binary mask (800×800×1)
```

**Key Features:**
- Pretrained EfficientNet-B2 encoder
- Attention gates at all decoder levels
- Combined BCE + Dice loss
- Sigmoid activation with 0.5 threshold

## Pipeline Overview

### Workflow

```mermaid
graph TD
    A[WSI + Annotations] --> B[Download & Validate]
    B --> C[Extract Point & Polygon Annotations]
    C --> D[Match Points to Nearest Arteries]
    D --> E[Crop Artery Regions with Margin]
    E --> F[Preprocess: 800×800, RGB, Normalize]
    F --> G[Model Inference]
    G --> H[Threshold & Post-process]
    H --> I[Resize to Original Dimensions]
    I --> J[Upload to DSA Collection]
    J --> K[Calculate Metrics]
    K --> L[Generate Excel Report]
    L --> M[Upload Results to DSA]
```

### Key Processing Steps

1. **Annotation Processing** (`artery_cropping.py`)
   - Extracts polygon boundaries and point markers
   - Matches each point to closest artery polygon
   - Crops WSI regions with configurable margin

2. **Preprocessing** (`dataset.py`)
   - Resize to 800×800 pixels
   - BGR → RGB conversion
   - Normalize to [0, 1] range

3. **Inference** (`get_prediction.py`)
   - Load EfficientNet-B2 U-Net model
   - Forward pass with sigmoid activation
   - Threshold at 0.5 for binary mask
   - Resize predictions to original crop dimensions

4. **Metrics Calculation** (`evaluate_csv.py`)
   - Hyalinosis area (pixels²)
   - Hyalinosis percentage (% of artery)
   - Mean thickness (distance transform)
   - Prediction confidence

5. **Upload & Visualization**
   - Upload prediction masks to DSA collection
   - Create annotation overlays on original WSI
   - Generate Excel report with quantitative metrics

## Output Files

### Generated in DSA

**Collections/HyalinosisSegmentation/outputs/**
- Prediction mask PNGs (resized to original crop dimensions)

**Item Files:**
- `hyalinosis_pipeline_results.xlsx` - Comprehensive metrics spreadsheet

**Annotations:**
- `Hyalinosis_Seg_output` - Overlay layer with prediction masks

### Excel Report Columns

| Column | Description |
|--------|-------------|
| Sr No | Sequential index |
| Slide Name | Original WSI filename |
| Cropped Artery Name | Generated crop filename |
| Cropped Artery Index | Point annotation index |
| Xmin, Ymin, Xmax, Ymax | Bounding box coordinates |
| Hyalinosis Area (pix²) | Total detected area |
| Hyalinosis Percentage (%) | Percentage of artery affected |
| Total Artery Area (pix²) | Total analyzed region |
| Mean Hyalinosis Thickness (pix) | Average thickness via distance transform |
| isMaskComplete | Whether contours detected successfully |
| Prediction Confidence | Ratio of positive pixels |

## Configuration

Edit `config.py` to customize:

```python
# Model settings
IMAGE_WIDTH = 800
IMAGE_HEIGHT = 800
THRESHOLD = 0.5

# Annotation names
POINT_ANNOTATION_NAME = 'Hyalinosis_Point'
ARTERY_POLYGON_ANNOTATION_NAME = 'arteries/arterioles'

# Cropping
DEFAULT_ARTERY_MARGIN = 50
```

## Project Structure

```
hyalseg/
├── bin/                          # Main processing scripts
│   ├── HyalinosisSegmentation.py    # Entry point
│   ├── artery_cropping.py           # Annotation & cropping
│   ├── get_prediction.py            # Model inference
│   ├── evaluate_csv.py              # Metrics calculation
│   ├── download_files.py            # File validation
│   └── utils.py                     # Helper functions
├── models/                       # Neural networks
│   ├── efficientnet_unet.py         # U-Net architectures
│   ├── dataset.py                   # PyTorch dataset
│   ├── losses.py                    # Loss functions
│   └── metrics.py                   # Evaluation metrics
├── utils.py                      # DSA/Girder utilities
├── config.py                     # Configuration
└── HyalinosisSegmentation.xml   # CLI interface definition
```

## Training Your Own Model

While this repository focuses on inference, the model architecture is available in `models/efficientnet_unet.py`:

```python
from hyalseg.models.efficientnet_unet import EfficientNetB2UNetAttention

# Initialize model
model = EfficientNetB2UNetAttention(
    num_classes=1,
    pretrained=True  # ImageNet weights
)

# Your training loop here
# Recommended: CombinedLoss (BCE + Dice)
from hyalseg.models.losses import CombinedLoss
criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)
```

## Docker Deployment

For DSA integration, the plugin runs in a Docker container:

```dockerfile
FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime

WORKDIR /app
COPY . /app

RUN pip install -e .

ENTRYPOINT ["python", "-m", "slicer_cli_web.cli_list_entrypoint"]
```

Build and deploy:
```bash
docker build -t hyalinosis-segmentation .
docker push your-registry/hyalinosis-segmentation:latest
```

## API Reference

### Main Entry Point

```python
def process_csv_and_generate_crops(
    gc: GirderClient,
    svs_file_path: str,
    item_id: str,
    dataset_dir: str,
    annotation_name_hyalinosis: str,
    annotation_name_arteries: str,
    artery_margin: int,
    save_flag: bool = True
) -> Tuple[str, dict]:
    """
    Process annotations and generate cropped artery images.
    
    Returns:
        tuple: (csv_path, box_coords_dict)
    """
```

### Model Inference

```python
def evaluate(
    gc: GirderClient,
    item_id: str,
    dataset_path: str,
    model_file_path: str,
    box_coords_dict: dict,
    threshold: float = 0.5,
    save_overlays: bool = True,
    method: str = 'basic'
) -> None:
    """
    Run inference on cropped artery images.
    """
```

## Troubleshooting

### Common Issues

**1. Model produces blank predictions**
- Check color channel order (BGR vs RGB)
- Verify normalization range [0, 1]
- Ensure model checkpoint matches architecture
- Try adjusting threshold (default 0.5)

**2. Annotations not found**
- Verify exact annotation names in DSA
- Check annotation layer names are case-sensitive
- Ensure annotations are published (not draft)

**3. CUDA out of memory**
- Reduce batch size (currently processes one at a time)
- Use smaller margin for cropping
- Consider using CPU inference

**4. Upload failures**
- Verify Girder API token has write permissions
- Check network connectivity to DSA instance
- Ensure collection exists or can be created

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

---

**Developed by the CMIL Lab at University of Florida**