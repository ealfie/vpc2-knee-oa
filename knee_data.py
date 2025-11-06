import os
import lightning as L
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets
from typing import Optional, Tuple
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2



class AlbumentationsImageFolder(datasets.ImageFolder):
    """ImageFolder that works with Albumentations transforms."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Preload all images in RAM
        self.images = {path: cv2.imread(path, cv2.IMREAD_GRAYSCALE) for path, _ in self.samples}

    def __getitem__(self, index):
        path, target = self.samples[index]

        # Load image as numpy array for Albumentations
        image = self.images[path]

        if self.transform is not None:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        if self.target_transform is not None:
            target = self.target_transform(target)
        
        return image, target


class KneeXrayDataModule(L.LightningDataModule):
    """Simple PyTorch Lightning Data Module using ImageFolder."""
    
    def __init__(
        self,
        data_dir: str = "./datasets/knee-oa-5classes",
        batch_size: int = 128,
        num_workers: int = 4,
        pin_memory: bool = True,
        
        # Individual augmentation controls
        use_rotation: bool = False,
        rotation_degrees: float = 5,
        use_horizontal_flip: bool = False,
        horizontal_flip_prob: float = 0.5,
        use_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        use_color_jitter: bool = False,
        brightness: float = 0.2,
        contrast: float = 0.2,
        resize_crop_scale: Tuple[float, float] = (0.8, 1.0),
        use_gaussian_blur: bool = False,
        blur_prob: float = 0.2,
        grayscale_prob: float = 0.0,  # Not applicable
        use_random_affine: bool = False,
        affine_translate: Tuple[float, float] = (0.1, 0.1),
        affine_scale: Tuple[float, float] = (0.9, 1.1),
        affine_shear: float = 5,
        
        # Class balancing through oversampling
        use_balanced_sampling: bool = False,
        oversampling_strategy: str = "sqrt",  # "linear", "sqrt", "log" - how aggressive to oversample
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        
        # Augmentation settings
        self.use_rotation = use_rotation
        self.rotation_degrees = rotation_degrees
        self.use_horizontal_flip = use_horizontal_flip
        self.horizontal_flip_prob = horizontal_flip_prob
        self.use_clahe = use_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.use_color_jitter = use_color_jitter
        self.brightness = brightness
        self.contrast = contrast
        self.resize_crop_scale = resize_crop_scale
        self.use_gaussian_blur = use_gaussian_blur
        self.blur_prob = blur_prob
        self.grayscale_prob = grayscale_prob
        self.use_random_affine = use_random_affine
        self.affine_translate = affine_translate
        self.affine_scale = affine_scale
        self.affine_shear = affine_shear
        
        # Class balancing settings
        self.use_balanced_sampling = use_balanced_sampling
        self.oversampling_strategy = oversampling_strategy
        
        # Grayscale normalization for Albumentations (0-1 range)
        self.mean = [0.485]  # Single channel for grayscale
        self.std = [0.229]
        
        # Class names will be set from dataset after setup
        self.classes = None
        self.num_classes = None
    
    def setup(self, stage: Optional[str] = None):
        """Setup datasets using ImageFolder."""
        
        # Training transforms with conditional augmentation
        train_transform = self._get_train_transforms()
        
        # Validation/test transforms without augmentation  
        val_transform = self._get_basic_transform()
        
        if stage == "fit" or stage is None:
            self.ds_train = AlbumentationsImageFolder(
                root=os.path.join(self.data_dir, "train"),
                transform=train_transform
            )
            self.ds_val = AlbumentationsImageFolder(
                root=os.path.join(self.data_dir, "val"), 
                transform=val_transform
            )
            
            # Set classes from the training dataset
            self.classes = self.ds_train.classes
            self.num_classes = len(self.classes)
        
        if stage == "test" or stage is None:
            self.ds_test = AlbumentationsImageFolder(
                root=os.path.join(self.data_dir, "test"),
                transform=val_transform
            )
            
            # Set classes from test dataset if training not loaded yet
            if self.classes is None:
                self.classes = self.ds_test.classes
                self.num_classes = len(self.classes)
    
    def _get_train_transforms(self):
        """Get training transforms using pure Albumentations for 224x224 grayscale images."""
        transform_list = []
        
        # Add augmentations based on settings
        if self.use_rotation:
            transform_list.append(
                A.Rotate(limit=self.rotation_degrees, p=1.0)
            )
        
        if self.use_horizontal_flip:
            transform_list.append(
                A.HorizontalFlip(p=self.horizontal_flip_prob)
            )
        
        if self.use_clahe:
            transform_list.append(
                A.CLAHE(
                    clip_limit=self.clahe_clip_limit,
                    tile_grid_size=self.clahe_tile_grid_size,
                    p=1.0
                )
            )
        
        if self.use_random_affine:
            transform_list.append(
                A.Affine(
                    translate_percent=self.affine_translate,
                    scale=self.affine_scale,
                    p=1.0
                )
            )
        
        if self.use_color_jitter:
            # For grayscale images, only brightness and contrast are meaningful
            transform_list.append(
                A.ColorJitter(
                    brightness=self.brightness,
                    contrast=self.contrast,
                    saturation=0,  # No saturation for grayscale
                    hue=0,  # No hue for grayscale
                    p=1.0
                )
            )
        
        if self.use_gaussian_blur:
            transform_list.append(
                A.GaussianBlur(
                    blur_limit=(3, 3),
                    sigma_limit=(0.1, 2.0),
                    p=self.blur_prob
                )
            )
        
        # Always add normalization and tensor conversion at the end
        transform_list.extend([
            A.Normalize(mean=self.mean[0], std=self.std[0]),  # Single values for grayscale
            ToTensorV2()
        ])
        
        return A.Compose(transform_list)

    def _get_basic_transform(self):
        """Basic transform for 224x224 grayscale X-ray images using Albumentations.
        If CLAHE is enabled for training, apply it here as well to keep validation/test
        preprocessing consistent with training.
        """
        transform_list = []
        if self.use_clahe:
            transform_list.append(
                A.CLAHE(
                    clip_limit=self.clahe_clip_limit,
                    tile_grid_size=self.clahe_tile_grid_size,
                    p=1.0
                )
            )
        transform_list.extend([
            A.Normalize(mean=self.mean[0], std=self.std[0]),  # Single values for grayscale
            ToTensorV2()
        ])
        return A.Compose(transform_list)

    def _get_class_distribution(self):
        """Get class distribution information from training dataset."""
        if not hasattr(self, 'ds_train') or self.ds_train is None:
            self.setup("fit")
        
        # Get class counts and basic statistics
        class_counts = Counter(self.ds_train.targets)
        total_samples = len(self.ds_train.targets)
        labels = list(self.ds_train.targets)
        
        return {
            'class_counts': class_counts,
            'total_samples': total_samples,
            'labels': labels,
            'max_count': max(class_counts.values()),
            'min_count': min(class_counts.values())
        }
    

    def _get_sampling_weights(self):
        """Calculate sampling weights for balanced training."""
        # Get class distribution info
        dist_info = self._get_class_distribution()
        
        class_counts = dist_info['class_counts']
        max_count = dist_info['max_count']
        
        # self._print_class_distribution(class_counts, total_samples, "Original class distribution")
        
        # Calculate target samples for each class based on strategy
        if self.oversampling_strategy == "linear":
            # Linear: all classes get same count as largest class
            target_counts = {cls: max_count for cls in class_counts.keys()}
        elif self.oversampling_strategy == "sqrt":
            # Square root: less aggressive oversampling
            target_counts = {cls: int(np.sqrt(max_count * class_counts[cls])) for cls in class_counts.keys()}
        elif self.oversampling_strategy == "log":
            # Logarithmic: very conservative oversampling
            target_counts = {cls: int(class_counts[cls] * np.log(max_count / class_counts[cls] + 1)) for cls in class_counts.keys()}
        else:
            # Default to linear
            target_counts = {cls: max_count for cls in class_counts.keys()}
        
        # Calculate sampling weight for each sample using a list comprehension
        sample_weights = [target_counts[t] / class_counts[t] for t in self.ds_train.targets]
        return sample_weights
    
    def train_dataloader(self):
        """Training DataLoader with optional balanced WeightedRandomSampler."""
        sampler = None
        if self.use_balanced_sampling:
            sample_weights = self._get_sampling_weights()
            if sample_weights is not None:
                sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True
                )

        return DataLoader(
            self.ds_train,
            batch_size=self.batch_size,
            shuffle=True,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

    def val_dataloader(self):
        return DataLoader(
            self.ds_val, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=self.pin_memory
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.ds_test, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=self.pin_memory
        )
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced datasets using sklearn."""
        # Ensure classes are loaded
        if self.num_classes is None:
            self.setup()
        
        # Double check that setup worked
        if self.num_classes is None:
            raise RuntimeError("Could not determine number of classes. Check that dataset directories exist.")
        
        # Get class distribution info
        dist_info = self._get_class_distribution()
        if dist_info is None:
            return torch.ones(self.num_classes)
        
        # Use sklearn to calculate balanced class weights
        class_weights = compute_class_weight(
            'balanced', 
            classes=np.arange(self.num_classes), 
            y=dist_info['labels']
        )
        return torch.tensor(class_weights, dtype=torch.float32)
    
    def get_stats(self):
        """Get comprehensive dataset statistics."""
        if not hasattr(self, 'ds_train'):
            self.setup()
        
        # Get class distribution for detailed stats
        dist_info = self._get_class_distribution()
        
        stats = {
            'num_classes': self.num_classes,
            'class_names': self.classes,
            'train_size': len(self.ds_train),
            'val_size': len(self.ds_val),
            'test_size': len(self.ds_test),
            'class_weights': self.get_class_weights(),
            'balanced_sampling': self.use_balanced_sampling,
            'oversampling_strategy': self.oversampling_strategy if self.use_balanced_sampling else None,
            'class_imbalance_ratio': dist_info['max_count'] / dist_info['min_count'],
        }

        return stats


if __name__ == "__main__":
    import json
    from torchvision.utils import save_image, make_grid
    from pathlib import Path

    def parse_arguments():
        import argparse

        parser = argparse.ArgumentParser(description="Test KneeXrayDataModule")
        parser.add_argument(
            "--data_dir",
            type=Path,
            required=True,
            default="./srcdata",
            help="Base directory for the dataset"
        )
        parser.add_argument(
            "--output_dir",
            type=Path,
            help="Directory to save sample images"
        )
        parser.add_argument(
            "--split",
            type=str,
            default="train",
            choices=["train", "val", "test"],
            help="Dataset split to sample from"
        )

        parser.add_argument("--wandb", action="store_true", help="Use Weights & Biases logging")

        parser.add_argument("--kwargs", type=str, default="{}", help="Additional kwargs for KneeXrayDataModule as JSON string")

        args = parser.parse_args() 

        args.kwargs = json.loads(args.kwargs)
        return args

    args = parse_arguments()

    # Test the data module
    print("Testing data module...")
    dm = KneeXrayDataModule(data_dir=args.data_dir, **args.kwargs)  # type: ignore
    dm.setup()
    
    print(dm.get_stats())
    print("\n")
    print(dm.get_class_weights())
    print("\n")

    # Test a batch
    if args.split == "train":
        loader = dm.train_dataloader()
    elif args.split == "val":
        loader = dm.val_dataloader()
    elif args.split == "test":
        loader = dm.test_dataloader()
    else:
        raise ValueError(f"Invalid split: {args.split}")

    batch = next(iter(loader))
    images, labels = batch
    print(f"Batch shape: {images.shape}, Labels: {labels}")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=False, exist_ok=True)
        # --- Save images ---
        for i, (img, lbl) in enumerate(zip(images, labels)):
            save_path = args.output_dir / f"{args.split}_{i}_label{lbl.item()}.png"
            save_image(img, save_path)
        print(f"Saved {len(images)} {args.split} samples to {args.output_dir}/")

    if args.wandb:
        import wandb
        print(dm.hparams)
        run = wandb.init(project="preview-knee-xray", config=dm.hparams)
        grid = make_grid(images, nrow=8, normalize=True, scale_each=True)
        wandb.log({f"{args.split}_samples": wandb.Image(grid)})
        for k, v in dm.get_stats().items():
            run.summary[f"dataset_stats/{k}"] = v

        wandb.finish()
