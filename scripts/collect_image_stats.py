#!/usr/bin/env python3
"""
Script to analyze an image dataset compatible with torchvision ImageFolder
and output statistics in TSV format.
"""

import argparse
import os
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
import sys
from tqdm import tqdm


def get_image_stats(image_path):
    """Extract pixel intensity statistics from an image."""
    try:
        # Open image and extract metadata
        with Image.open(image_path) as img:
            # Get original image format and mode
            original_format = img.format.lower() if img.format else 'unknown'
            original_mode = img.mode
            
            # Count number of channels based on mode
            if original_mode in ['1', 'L']:  # Binary or grayscale
                num_channels = 1
            elif original_mode in ['RGB', 'HSV', 'LAB']:  # 3-channel color
                num_channels = 3
            elif original_mode in ['RGBA', 'CMYK']:  # 4-channel
                num_channels = 4
            else:
                num_channels = len(img.getbands()) if hasattr(img, 'getbands') else 1
            
            # Convert to RGB if needed to ensure consistent processing
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Get image dimensions
            width, height = img.size
            
            # Convert to numpy array and flatten for statistics
            img_array = np.array(img)
            pixels = img_array.flatten()
            
            # Calculate percentiles and statistics
            percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
            percentile_values = np.percentile(pixels, percentiles)
            
            mean_intensity = round(np.mean(pixels), 1)
            std_intensity = round(np.std(pixels), 1)
            
            # Create percentile dictionary
            percentile_dict = {f'p{p}': val for p, val in zip(percentiles, percentile_values)}
            
            result = {
                'mean_intensity': mean_intensity,
                'stddev_intensity': std_intensity,
                'height': height,
                'width': width,
                'image_format': original_format,
                'num_channels': num_channels
            }
            
            # Add percentiles to result
            result.update(percentile_dict)
            
            return result
    except Exception as e:
        print(f"Error processing {image_path}: {e}", file=sys.stderr)
        return None


def analyze_dataset(dataset_root, output_file=None):
    """
    Analyze an ImageFolder-compatible dataset and generate statistics.
    
    Expected structure:
    dataset_root/
        train/
            class1/
                image1.jpg
                image2.jpg
            class2/
                ...
        val/
            class1/
                ...
        test/
            class1/
                ...
    """
    dataset_root = Path(dataset_root)
    
    if not dataset_root.exists():
        raise ValueError(f"Dataset root {dataset_root} does not exist")
    
    results = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # First pass: count total images for progress bar
    total_images = 0
    for split_dir in dataset_root.iterdir():
        if not split_dir.is_dir():
            continue
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            image_files = [f for f in class_dir.iterdir() 
                          if f.is_file() and f.suffix.lower() in image_extensions]
            total_images += len(image_files)
    
    # Process images with progress bar
    with tqdm(total=total_images, desc="Processing images", unit="img") as pbar:
        # Iterate through splits (train, val, test)
        for split_dir in dataset_root.iterdir():
            if not split_dir.is_dir():
                continue
                
            split_name = split_dir.name
            
            # Iterate through class directories
            for class_dir in split_dir.iterdir():
                if not class_dir.is_dir():
                    continue
                    
                class_name = class_dir.name
                
                # Process all images in this class directory
                image_files = [f for f in class_dir.iterdir() 
                              if f.is_file() and f.suffix.lower() in image_extensions]
                
                for image_file in image_files:
                    pbar.set_postfix_str(f"{split_name}/{class_name}")
                    
                    stats = get_image_stats(image_file)
                    if stats is not None:
                        stats.update({
                            'class_name': class_name,
                            'split_name': split_name,
                            'file_name': image_file.name
                        })
                        results.append(stats)
                    
                    pbar.update(1)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Reorder columns to match requested format
    column_order = [
        'p5', 'p10', 'p15', 'p20', 'p25', 'p30', 'p35', 'p40', 'p45', 'p50', 
        'p55', 'p60', 'p65', 'p70', 'p75', 'p80', 'p85', 'p90', 'p95',
        'mean_intensity', 'stddev_intensity',
        'height', 'width',
        'image_format', 'num_channels',
        'class_name', 'split_name', 'file_name'
    ]
    df = df[column_order]
    
    # Output results
    if output_file:
        df.to_csv(output_file, sep='\t', index=False)
        print(f"Results saved to {output_file}")
    else:
        # Output to stdout
        print(df.to_csv(sep='\t', index=False))
    
    # Print summary statistics
    print(f"\nDataset Summary:", file=sys.stderr)
    print(f"Total images processed: {len(df)}", file=sys.stderr)
    print(f"Splits: {sorted(df['split_name'].unique())}", file=sys.stderr)
    print(f"Classes: {sorted(df['class_name'].unique())}", file=sys.stderr)
    print(f"Images per split:", file=sys.stderr)
    print(df['split_name'].value_counts().to_string(), file=sys.stderr)
    print(f"Images per class:", file=sys.stderr)
    print(df['class_name'].value_counts().to_string(), file=sys.stderr)

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Analyze image dataset and output pixel intensity statistics"
    )
    parser.add_argument(
        "dataset_root",
        help="Root directory of the dataset (ImageFolder compatible structure)"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output TSV file (if not specified, outputs to stdout)"
    )
    
    args = parser.parse_args()
    
    try:
        analyze_dataset(args.dataset_root, args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()