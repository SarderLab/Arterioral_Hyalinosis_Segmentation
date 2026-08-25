import sys
from setuptools import find_packages

try:
    from skbuild import setup
except ImportError:
    sys.stderr.write("""scikit-build is required to build from source or run tox.
Please run:
  python -m pip install scikit-build
""")
    sys.exit(1)

setup(
    name='Hyalinosis_Segmentation',
    use_scm_version={'local_scheme': 'no-local-version',
                     'fallback_version': '0.0.0'},
    description='A Python plugin for performing Hyalinosis Segmentation in renal arterioles',
    long_description_content_type='text/x-rst',
    author='Durga Sritha Dongla',
    author_email='durgasrit.dongla@ufl.edu',
    url='https://github.com/SarderLab/Arterioral_Hyalinosis_Segmentation',
    packages=find_packages(exclude=['tests', '*_test*']),
    package_dir={
        'hyalseg': 'hyalseg',
    },
    include_package_data=True,
    install_requires=[
        # retire-girder-dependency: girder-client/girder-slicer-cli-web/ctk-cli dropped —
        # I/O now goes through storage_client.py (StorageClient) against the first-party storage API
        'requests',
        # Scientific packages
        'numpy',
        'pandas',
        'openpyxl',
        'matplotlib',
        'scipy',
        'scikit-learn',
        'scikit-image',
        # Image processing
        'opencv-python',
        'tifffile==2023.7.10',
        'tiffslide==2.4.0',
        'Pillow',
        # Geometry
        'shapely',
        # Deep learning
        'torch',
        'torchvision',
        'timm>=0.9.0',  # For EfficientNet
        # Data augmentation
        'albumentations>=1.0.0',
        # Utilities
        'tqdm',
        'numcodecs==0.12.1',
        'zarr==2.18.2',
    ],
    license='Apache Software License 2.0',
    keywords='Hyalinosis Segmentation, Medical Imaging',
    classifiers=[
        'Development Status :: 4 - Beta',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Medical Science Apps.',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    zip_safe=False,
    python_requires='>=3.9',
)