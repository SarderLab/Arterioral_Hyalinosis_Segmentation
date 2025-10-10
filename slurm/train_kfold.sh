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
# K-Fold Cross-Validation Training Script for Hyalinosis Segmentation
# ============================================================================

echo "============================================================================"
echo "JOB INFORMATION"
echo "============================================================================"
echo "Job ID: $SLURM_JOBID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_JOB_NODELIST"
echo "Working Directory: $SLURM_SUBMIT_DIR"
echo "Number of CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: 48GB"
echo "GPU: L4:1"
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
if python -c 'import torch; print(torch.cuda.is_available())' | grep -q "True"; then
    echo "CUDA version: $(python -c 'import torch; print(torch.version.cuda)')"
    echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
fi
echo "============================================================================"

# Start training
echo ""
echo "============================================================================"
echo "STARTING K-FOLD TRAINING"
echo "============================================================================"
date

# Run training with EfficientNetB2-UNet (Full model with all attention gates)
python scripts/train_kfold.py \
    --model_type full \
    --epochs 100 \
    --batch_size 8 \
    --lr 5e-5 \
    --k_folds 5 \
    --patience 10 \
    --seed 42 \
    --num_workers 4

# Capture exit code
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "Status: SUCCESS"
else
    echo "Status: FAILED"
fi

exit $EXIT_CODE