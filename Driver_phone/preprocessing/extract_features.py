"""
Feature extraction and caching pipeline
Pre-extracts spatial, geometric, and phone detection features to speed up training
Saves features to disk to avoid recomputing during each epoch
"""
import os
import json
import logging
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch
from torch.utils.data import DataLoader
import h5py
from collections import defaultdict

# Import from project
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import Config
from data.data import DriverDistractionDataset, get_dataloader
from models.model import (
    ConvNeXtSpatialExtractor,
    MediaPipeGeometricExtractor,
    YOLOPhoneDetector
)

# Logger setup
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extract and cache features from all three streams
    Saves features in HDF5 format for efficient loading during training
    """
    
    def __init__(self, device=None):
        """
        Args:
            device: torch device (cuda/cpu)
        """
        self.device = device or Config.DEVICE
        self.cache_dir = Config.FEATURES_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize extractors
        logger.info("Initializing feature extractors...")
        
        self.spatial_extractor = None
        self.geometric_extractor = None
        self.phone_detector = None
        
        if Config.CACHE_SPATIAL_FEATURES:
            logger.info("Loading ConvNeXt-Tiny...")
            self.spatial_extractor = ConvNeXtSpatialExtractor(
                pretrained=Config.CONVNEXT_PRETRAINED,
                freeze_backbone=False
            ).to(self.device)
            self.spatial_extractor.eval()
        
        if Config.CACHE_GEOMETRIC_FEATURES:
            logger.info("Loading MediaPipe Holistic...")
            self.geometric_extractor = MediaPipeGeometricExtractor()
            # MediaPipe runs on CPU
        
        if Config.CACHE_PHONE_FEATURES:
            logger.info("Loading YOLO11n...")
            self.phone_detector = YOLOPhoneDetector(
                model_path=Config.YOLO_MODEL_PATH
            )
            # YOLO runs on CPU for detection, features on GPU
        
        logger.info("Feature extractors initialized")
    
    def get_cache_path(self, split, feature_type):
        """
        Get cache file path for specific split and feature type
        
        Args:
            split: 'train' or 'val'
            feature_type: 'spatial', 'geometric', or 'phone'
        
        Returns:
            Path to HDF5 cache file
        """
        filename = f"{split}_{feature_type}_features.h5"
        return self.cache_dir / filename
    
    def extract_features_batch(self, sequences):
        """
        Extract features from a batch of sequences
        
        Args:
            sequences: (B, T, C, H, W) tensor
        
        Returns:
            dict with 'spatial', 'geometric', 'phone' features
        """
        features = {}
        
        sequences = sequences.to(self.device)
        
        with torch.no_grad():
            # Extract spatial features
            if self.spatial_extractor is not None:
                spatial_feats = self.spatial_extractor(sequences)  # (B, T, 768)
                features['spatial'] = spatial_feats.cpu().numpy()
            
            # Extract geometric features
            if self.geometric_extractor is not None:
                geometric_feats = self.geometric_extractor(sequences)  # (B, T, 256)
                features['geometric'] = geometric_feats.cpu().numpy()
            
            # Extract phone detection features
            if self.phone_detector is not None:
                phone_feats = self.phone_detector(sequences)  # (B, T, 128)
                features['phone'] = phone_feats.cpu().numpy()
        
        return features
    
    def extract_and_cache(self, split='train', batch_size=4):
        """
        Extract and cache all features for a dataset split
        
        Args:
            split: 'train' or 'val'
            batch_size: Batch size for extraction (lower to avoid OOM)
        """
        logger.info(f"Extracting features for {split} split...")
        
        # Create dataloader
        dataloader = get_dataloader(
            split=split,
            batch_size=batch_size,
            shuffle=False,  # Keep order for indexing
            mixed_batch=False
        )
        
        # Storage for features
        all_spatial_features = []
        all_geometric_features = []
        all_phone_features = []
        all_labels = []
        all_subjects = []
        
        # Extract features batch by batch
        for batch_idx, (sequences, labels, subjects) in enumerate(tqdm(dataloader, desc=f"Extracting {split}")):
            # Extract features
            features = self.extract_features_batch(sequences)
            
            # Store features
            if 'spatial' in features:
                all_spatial_features.append(features['spatial'])
            if 'geometric' in features:
                all_geometric_features.append(features['geometric'])
            if 'phone' in features:
                all_phone_features.append(features['phone'])
            
            # Store labels and subjects
            all_labels.append(labels.numpy())
            all_subjects.extend(subjects)
        
        # Concatenate all batches
        if all_spatial_features:
            all_spatial_features = np.concatenate(all_spatial_features, axis=0)
        if all_geometric_features:
            all_geometric_features = np.concatenate(all_geometric_features, axis=0)
        if all_phone_features:
            all_phone_features = np.concatenate(all_phone_features, axis=0)
        
        all_labels = np.concatenate(all_labels, axis=0)
        
        # Save to HDF5 files
        logger.info(f"Saving features to cache...")
        
        if all_spatial_features:
            self._save_features_h5(
                self.get_cache_path(split, 'spatial'),
                all_spatial_features,
                all_labels,
                all_subjects
            )
            logger.info(f"Spatial features saved: {all_spatial_features.shape}")
        
        if all_geometric_features:
            self._save_features_h5(
                self.get_cache_path(split, 'geometric'),
                all_geometric_features,
                all_labels,
                all_subjects
            )
            logger.info(f"Geometric features saved: {all_geometric_features.shape}")
        
        if all_phone_features:
            self._save_features_h5(
                self.get_cache_path(split, 'phone'),
                all_phone_features,
                all_labels,
                all_subjects
            )
            logger.info(f"Phone features saved: {all_phone_features.shape}")
        
        # Save metadata
        metadata = {
            'split': split,
            'num_samples': len(all_labels),
            'num_classes': Config.NUM_CLASSES,
            'class_names': Config.CLASS_NAMES,
            'sequence_length': Config.SEQUENCE_LENGTH,
            'spatial_dim': all_spatial_features.shape[-1] if all_spatial_features else None,
            'geometric_dim': all_geometric_features.shape[-1] if all_geometric_features else None,
            'phone_dim': all_phone_features.shape[-1] if all_phone_features else None,
        }
        
        metadata_path = self.cache_dir / f"{split}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Features extraction complete for {split} split")
        logger.info(f"Total samples: {len(all_labels)}")
    
    def _save_features_h5(self, filepath, features, labels, subjects):
        """
        Save features to HDF5 file
        
        Args:
            filepath: Path to save HDF5 file
            features: numpy array of features (N, T, D)
            labels: numpy array of labels (N,)
            subjects: list of subject IDs
        """
        with h5py.File(filepath, 'w') as f:
            f.create_dataset('features', data=features, compression='gzip')
            f.create_dataset('labels', data=labels)
            
            # Store subjects as strings
            dt = h5py.string_dtype(encoding='utf-8')
            f.create_dataset('subjects', data=subjects, dtype=dt)
    
    def load_cached_features(self, split, feature_type):
        """
        Load cached features from HDF5 file
        
        Args:
            split: 'train' or 'val'
            feature_type: 'spatial', 'geometric', or 'phone'
        
        Returns:
            dict with 'features', 'labels', 'subjects'
        """
        filepath = self.get_cache_path(split, feature_type)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Cache file not found: {filepath}")
        
        logger.info(f"Loading cached {feature_type} features from {filepath}")
        
        with h5py.File(filepath, 'r') as f:
            features = f['features'][:]
            labels = f['labels'][:]
            subjects = f['subjects'][:].astype(str)
        
        return {
            'features': features,
            'labels': labels,
            'subjects': subjects
        }
    
    def check_cache_exists(self, split):
        """
        Check if all required cache files exist for a split
        
        Args:
            split: 'train' or 'val'
        
        Returns:
            bool indicating if cache exists
        """
        required_types = []
        
        if Config.CACHE_SPATIAL_FEATURES:
            required_types.append('spatial')
        if Config.CACHE_GEOMETRIC_FEATURES:
            required_types.append('geometric')
        if Config.CACHE_PHONE_FEATURES:
            required_types.append('phone')
        
        for feature_type in required_types:
            filepath = self.get_cache_path(split, feature_type)
            if not filepath.exists():
                return False
        
        # Check metadata
        metadata_path = self.cache_dir / f"{split}_metadata.json"
        if not metadata_path.exists():
            return False
        
        return True
    
    def extract_single_sequence(self, sequence):
        """
        Extract features from a single sequence (for inference)
        
        Args:
            sequence: (T, C, H, W) or (1, T, C, H, W) tensor
        
        Returns:
            dict with features
        """
        if sequence.dim() == 4:
            sequence = sequence.unsqueeze(0)  # Add batch dimension
        
        return self.extract_features_batch(sequence)


class CachedFeaturesDataset(torch.utils.data.Dataset):
    """
    Dataset that loads pre-extracted features instead of raw images
    Much faster for training
    """
    
    def __init__(self, split='train'):
        """
        Args:
            split: 'train' or 'val'
        """
        self.split = split
        self.cache_dir = Config.FEATURES_CACHE_DIR
        
        # Load all features
        logger.info(f"Loading cached features for {split} split...")
        
        self.features = {}
        
        if Config.CACHE_SPATIAL_FEATURES:
            spatial_data = self._load_h5(f"{split}_spatial_features.h5")
            self.features['spatial'] = spatial_data['features']
        
        if Config.CACHE_GEOMETRIC_FEATURES:
            geometric_data = self._load_h5(f"{split}_geometric_features.h5")
            self.features['geometric'] = geometric_data['features']
        
        if Config.CACHE_PHONE_FEATURES:
            phone_data = self._load_h5(f"{split}_phone_features.h5")
            self.features['phone'] = phone_data['features']
        
        # Load labels and subjects (same across all feature types)
        first_key = list(self.features.keys())[0]
        self.labels = spatial_data['labels'] if 'spatial' in self.features else geometric_data['labels'] if 'geometric' in self.features else phone_data['labels']
        self.subjects = spatial_data['subjects'] if 'spatial' in self.features else geometric_data['subjects'] if 'geometric' in self.features else phone_data['subjects']
        
        logger.info(f"Loaded {len(self.labels)} samples from {split} cache")
    
    def _load_h5(self, filename):
        """Load HDF5 file"""
        filepath = self.cache_dir / filename
        
        with h5py.File(filepath, 'r') as f:
            data = {
                'features': f['features'][:],
                'labels': f['labels'][:],
                'subjects': f['subjects'][:].astype(str)
            }
        
        return data
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        """
        Get pre-extracted features
        
        Returns:
            features: dict with spatial/geometric/phone features
            label: class label
            subject: subject ID
        """
        features_dict = {}
        
        for key, features in self.features.items():
            features_dict[key] = torch.tensor(features[idx], dtype=torch.float32)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        subject = self.subjects[idx]
        
        return features_dict, label, subject


def get_cached_dataloader(split='train', batch_size=None, shuffle=True):
    """
    Create DataLoader for cached features
    
    Args:
        split: 'train' or 'val'
        batch_size: Batch size (None uses config default)
        shuffle: Whether to shuffle
    
    Returns:
        DataLoader instance
    """
    batch_size = batch_size or Config.BATCH_SIZE
    dataset = CachedFeaturesDataset(split=split)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        persistent_workers=Config.PERSISTENT_WORKERS
    )


def extract_all_features(force_recompute=False):
    """
    Extract and cache features for all splits
    
    Args:
        force_recompute: If True, recompute even if cache exists
    """
    extractor = FeatureExtractor()
    
    for split in ['train', 'val']:
        # Check if cache exists
        if not force_recompute and extractor.check_cache_exists(split):
            logger.info(f"Cache already exists for {split} split, skipping extraction")
            continue
        
        # Extract and cache
        extractor.extract_and_cache(split=split, batch_size=4)
    
    logger.info("All features extracted and cached successfully!")


def verify_cached_features():
    """
    Verify that cached features can be loaded correctly
    """
    logger.info("Verifying cached features...")
    
    for split in ['train', 'val']:
        try:
            dataset = CachedFeaturesDataset(split=split)
            logger.info(f"{split} cache verified: {len(dataset)} samples")
            
            # Test loading one sample
            features_dict, label, subject = dataset[0]
            logger.info(f"Sample features shapes:")
            for key, features in features_dict.items():
                logger.info(f"  {key}: {features.shape}")
            logger.info(f"  label: {label}")
            logger.info(f"  subject: {subject}")
            
        except Exception as e:
            logger.error(f"Error verifying {split} cache: {e}")
            raise
    
    logger.info("Cache verification complete!")


def compute_feature_statistics():
    """
    Compute statistics of cached features (mean, std, min, max)
    Useful for understanding feature distributions
    """
    logger.info("Computing feature statistics...")
    
    stats = {}
    
    for split in ['train', 'val']:
        dataset = CachedFeaturesDataset(split=split)
        split_stats = {}
        
        # Gather all features
        all_features = defaultdict(list)
        for i in tqdm(range(len(dataset)), desc=f"Computing stats for {split}"):
            features_dict, _, _ = dataset[i]
            for key, features in features_dict.items():
                all_features[key].append(features.numpy())
        
        # Compute statistics
        for key, features_list in all_features.items():
            features_array = np.array(features_list)  # (N, T, D)
            
            split_stats[key] = {
                'mean': float(np.mean(features_array)),
                'std': float(np.std(features_array)),
                'min': float(np.min(features_array)),
                'max': float(np.max(features_array)),
                'shape': features_array.shape
            }
        
        stats[split] = split_stats
    
    # Save statistics
    stats_path = Config.FEATURES_CACHE_DIR / "feature_statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    
    logger.info(f"Feature statistics saved to {stats_path}")
    
    # Print statistics
    for split, split_stats in stats.items():
        logger.info(f"\n{split.upper()} Statistics:")
        for feature_type, stats_dict in split_stats.items():
            logger.info(f"  {feature_type}:")
            for stat_name, value in stats_dict.items():
                logger.info(f"    {stat_name}: {value}")


# Command-line interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract and cache features")
    parser.add_argument('--extract', action='store_true', help='Extract all features')
    parser.add_argument('--verify', action='store_true', help='Verify cached features')
    parser.add_argument('--stats', action='store_true', help='Compute feature statistics')
    parser.add_argument('--force', action='store_true', help='Force recompute even if cache exists')
    parser.add_argument('--split', type=str, default='both', choices=['train', 'val', 'both'],
                        help='Which split to process')
    
    args = parser.parse_args()
    
    if args.extract:
        if args.split == 'both':
            extract_all_features(force_recompute=args.force)
        else:
            extractor = FeatureExtractor()
            extractor.extract_and_cache(split=args.split, batch_size=4)
    
    if args.verify:
        verify_cached_features()
    
    if args.stats:
        compute_feature_statistics()
    
    if not any([args.extract, args.verify, args.stats]):
        # Default: extract and verify
        logger.info("No arguments provided, running full pipeline...")
        extract_all_features(force_recompute=args.force)
        verify_cached_features()
        compute_feature_statistics()