#!/bin/bash
#SBATCH --account=pinaki.sarder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=20:00:00
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --job-name="hyalinosis_kfold"

# Generate datetime-based log filename
DATETIME=$(date +"%m%d%y_%H%M%S")
LOGFILE="logs/hyalinosis_effnetb2_kfold_${DATETIME}.out"

# Redirect all output to the log file
exec > "${LOGFILE}" 2>&1

# ============================================================================
# Model Evaluation Script for Hyalinosis Segmentation
# ============================================================================

echo "============================================================================"
echo "JOB INFORMATION"
echo "============================================================================"
echo "Job ID: $SLURM_JOBID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_JOB_NODELIST"
echo "Working Directory: $SLURM_SUBMIT_DIR"
echo "============================================================================"

# Check if MODEL_UID is provided
if [ -z "$1" ]; then
    echo "ERROR: Model UID not provided!"
    echo "Usage: sbatch slurm/evaluate.sh <model_uid> [model_type]"
    echo "Example: sbatch slurm/evaluate.sh Kfold4 full"
    exit 1
fi

MODEL_UID=$1
MODEL_TYPE=${2:-full}  # Default to 'full' if not specified

echo ""
echo "Evaluation Configuration:"
echo "  Model UID: $MODEL_UID"
echo "  Model Type: $MODEL_TYPE"
echo "============================================================================"

# Load conda environment
echo ""
echo "Loading conda environment..."
module load conda
conda activate PTEnv

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Print environment info
echo ""
echo "============================================================================"
echo "ENVIRONMENT"
echo "============================================================================"
python --version
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "============================================================================"

# Run evaluation with visualizations and predictions
python scripts/evaluate.py \
    --uid $MODEL_UID \
    --model_type $MODEL_TYPE \
    --save_predictions \
    --visualize \
    --threshold 0.5 \
    --num_workers 8

# Capture exit code
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "Status: SUCCESS"
else
    echo "Status: FAILED"
fi


exit $EXIT_CODE