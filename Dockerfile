FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
LABEL maintainer="Your Name <your.email@example.com>"

LABEL com.nvidia.volumes.needed="nvidia_driver"

# Install system dependencies
RUN apt-get update && \
    apt-get install --yes --no-install-recommends \
    # OpenCV dependencies
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libfontconfig1 \
    libfreetype6 \
    # For installing pip
    curl \
    ca-certificates \
    # For versioning
    git \
    # For convenience
    wget \
    # Needed for building
    build-essential \
    # Can speed up large_image caching
    memcached \
    # Used to reduce docker image size
    rdfind \
    && \
    # Clean up to reduce docker size
    apt-get autoremove && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Set up Hyalinosis Segmentation directory
ENV hyalseg_path=/hyalseg
RUN mkdir -p $hyalseg_path

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools && \
    # retire-girder-dependency: girder-client dropped here too — this pipeline's own I/O was
    # rewritten to storage_client.py (see setup.py), this leftover install was never removed.
    pip install --no-cache-dir scipy && \
    # Install other dependencies to save time in the main install step
    pip install --no-cache-dir importlib opencv-python pandas scikit-learn matplotlib && \
    # Clean up
    rm -rf /root/.cache/pip/* && \
    # Make duplicate files not take extra space in the docker image
    rdfind -minsize 32768 -makehardlinks true -makeresultsfile false /usr/local

# Copy application files
COPY . $hyalseg_path/
WORKDIR $hyalseg_path

# Install Hyalinosis Segmentation and its dependencies
RUN pip install --no-cache-dir scikit-build Cython numpy py-cpuinfo && \
pip install --no-cache-dir --no-build-isolation . && \
    rm -rf /root/.cache/pip/* && \
    # Make duplicate files not take extra space in the docker image
    rdfind -minsize 32768 -makehardlinks true -makeresultsfile false /usr/local

# Show what was installed
RUN pip freeze

# Pregenerate font cache
RUN python -c "from matplotlib import pylab"

# Set environment variables
ENV NUMBA_DISABLE_JIT=1
ENV NUMBA_CACHE_DIR=$hyalseg_path/
ENV PYTHONUNBUFFERED=TRUE

# Set working directory to CLI location
WORKDIR $hyalseg_path/hyalseg/cli
ENV PYTHONPATH="/hyalseg"
LABEL entry_path=$hyalseg_path/hyalseg/cli

# retire-girder-dependency: no more slicer_cli_web CLI-XML entrypoint to smoke-test at build time;
# import the rewritten entrypoint's dependencies instead so a broken dependency combination still
# fails the build the same way the old check did
RUN python -c "import torch, cv2, tiffslide, shapely, requests"

# Set entrypoint — env vars (ITEM_ID, STORAGE_API_URL, JOB_AUTH_TOKEN, MODEL_ID,
# ARTERY_CROPPING_MARGIN, REQUIRE_GPU) replace the old CLI-XML flags, so this runs the entrypoint
# script directly instead of going through slicer_cli_web.cli_list_entrypoint.
ENTRYPOINT ["python", "HyalinosisSegmentation/HyalinosisSegmentation.py"]


# pip install --no-cache-dir "tifffile==2023.4.12" && \
# pip install --no-cache-dir "tiffslide==1.5.0" && \
# pip install --no-cache-dir "numcodecs==0.11.0" && \