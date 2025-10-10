"""
WSI File Download Utilities for Digital Slide Archive

This module provides functions for downloading whole slide image (WSI) files
from DSA/Girder.
"""
import os
from pathlib import Path
import girder_client


def download_single_file(gc, item_id, item_name, save_dir):
    """
    Download a single WSI file from DSA.
    
    Args:
        gc: Girder client
        item_id: Item ID in DSA
        item_name: Name of the item/file
        save_dir: Directory to save the file
    
    Returns:
        bool: True if successful, False otherwise
    """
    save_path = Path(save_dir) / item_name
    
    # Check if file already exists
    if save_path.exists():
        print(f"  ✓ File already exists: {item_name}")
        return True
    
    try:
        # Get file info
        item_files = gc.get(f'item/{item_id}/files')
        svs_file_id = None
        
        for file_info in item_files:
            if file_info['name'] == item_name:
                svs_file_id = file_info['_id']
                break
        
        if not svs_file_id:
            print(f"  ✗ No file found for item {item_id} with name {item_name}")
            return False
        
        # Download file
        print(f"  Downloading: {item_name}")
        gc.downloadFile(svs_file_id, str(save_path))
        print(f"  ✓ Downloaded: {item_name}")
        return True
    
    except girder_client.HttpError as e:
        print(f"  ✗ HTTP error downloading {item_name}: {e}")
        return False
    except Exception as e:
        print(f"  ✗ Error downloading {item_name}: {e}")
        return False


def download_svs_files(csv_path, folder_name, wsi_dir, gc):
    """
    Download SVS files listed in a CSV file.
    
    Args:
        csv_path: Path to CSV file with columns 'Item Name' and 'Item ID'
        folder_name: Name of folder to save files in
        wsi_dir: Base directory for WSI files
        gc: Girder client
    
    Returns:
        int: Number of files successfully downloaded
    """
    import csv
    
    wsi_dir_path = Path(wsi_dir) / folder_name
    wsi_dir_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDownloading WSI files to: {wsi_dir_path}")
    print("-" * 80)
    
    count = 0
    with open(csv_path, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row in reader:
            item_name = row['Item Name'].strip()
            item_id = row['Item ID'].strip()
            
            if download_single_file(gc, item_id, item_name, wsi_dir_path):
                count += 1
    
    print("-" * 80)
    print(f"✓ Downloaded {count} files successfully")
    
    return count


def download_files_from_folder(gc, folder_id, save_dir, file_extensions=None):
    """
    Download all files from a DSA folder.
    
    Args:
        gc: Girder client
        folder_id: Folder ID in DSA
        save_dir: Directory to save files
        file_extensions: Optional list of file extensions to filter (e.g., ['.svs', '.tif'])
    
    Returns:
        int: Number of files downloaded
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDownloading files from folder to: {save_dir}")
    print("-" * 80)
    
    try:
        files = list(gc.listItem(folder_id))
        print(f"Found {len(files)} items in folder")
        
        count = 0
        for file_item in files:
            item_name = file_item['name']
            item_id = file_item['_id']
            
            # Filter by extension if specified
            if file_extensions:
                if not any(item_name.endswith(ext) for ext in file_extensions):
                    continue
            
            if download_single_file(gc, item_id, item_name, save_dir):
                count += 1
        
        print("-" * 80)
        print(f"✓ Downloaded {count} files")
        return count
    
    except Exception as e:
        print(f"✗ Error downloading from folder: {e}")
        return 0


def get_download_info(gc, item_id):
    """
    Get information about files available for download.
    
    Args:
        gc: Girder client
        item_id: Item ID in DSA
    
    Returns:
        dict: File information
    """
    try:
        item_files = gc.get(f'item/{item_id}/files')
        
        info = {
            'num_files': len(item_files),
            'files': []
        }
        
        for file_info in item_files:
            info['files'].append({
                'name': file_info['name'],
                'size': file_info['size'],
                'file_id': file_info['_id']
            })
        
        return info
    
    except Exception as e:
        print(f"Error getting file info: {e}")
        return None


def print_download_info(gc, item_id, item_name):
    """
    Print download information for an item.
    
    Args:
        gc: Girder client
        item_id: Item ID
        item_name: Item name for display
    """
    print(f"\nDownload info for {item_name}:")
    print("-" * 60)
    
    info = get_download_info(gc, item_id)
    
    if info:
        print(f"  Number of files: {info['num_files']}")
        
        for file_info in info['files']:
            size_mb = file_info['size'] / (1024 * 1024)
            print(f"    - {file_info['name']}: {size_mb:.2f} MB")
    else:
        print("  Could not retrieve file information")


def verify_downloads(csv_path, wsi_dir, folder_name):
    """
    Verify that all files in CSV have been downloaded.
    
    Args:
        csv_path: Path to CSV file
        wsi_dir: Base WSI directory
        folder_name: Folder name
    
    Returns:
        tuple: (downloaded_count, missing_count, missing_files)
    """
    import csv
    
    wsi_dir_path = Path(wsi_dir) / folder_name
    
    downloaded = []
    missing = []
    
    with open(csv_path, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row in reader:
            item_name = row['Item Name'].strip()
            file_path = wsi_dir_path / item_name
            
            if file_path.exists():
                downloaded.append(item_name)
            else:
                missing.append(item_name)
    
    print("\nDownload Verification:")
    print("-" * 60)
    print(f"  Downloaded: {len(downloaded)}")
    print(f"  Missing: {len(missing)}")
    
    if missing:
        print("\n  Missing files:")
        for name in missing:
            print(f"    - {name}")
    
    return len(downloaded), len(missing), missing


if __name__ == "__main__":
    print("WSI Download Module")
    print("=" * 80)
    print("\nThis module provides functions for downloading WSI files from DSA.")
    print("\nMain functions:")
    print("  - download_single_file(gc, item_id, item_name, save_dir)")
    print("  - download_svs_files(csv_path, folder_name, wsi_dir, gc)")
    print("  - verify_downloads(csv_path, wsi_dir, folder_name)")
    print("=" * 80)