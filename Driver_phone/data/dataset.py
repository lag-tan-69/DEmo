"""
Complete dataset pipeline: preprocessing, augmentation, sequence creation
Handles State Farm dataset with subject-based splitting
"""
import os
import json
import random
import logging
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# Logger setup
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Configuration
class Config:
    # Paths
    RAW_TRAIN_DIR = Path("/home/tataadm/transport/Tana/Driver_phone_use_detection/imgs/train")
    DRIVER_CSV = Path("/home/tataadm/transport/Tana/Driver_phone_use_detection/driver_imgs_list.csv")
    CACHE_DIR = Path("data/cache")
    
    # Class mapping: State Farm 10 classes -> 5 classes
    CLASS_MAPPING = {
        'c0': 0, 'c1': 1, 'c2': 2, 'c3': 1, 'c4': 2,
        'c5': 3, 'c6': 3, 'c7': 3, 'c8': 3, 'c9': 4
    }
    CLASS_NAMES = ['safe', 'texting', 'calling', 'distracted', 'passenger']
    
    # Dataset params
    SEQUENCE_LENGTH = 30
    IMAGE_SIZE = (224, 224)
    VAL_SPLIT = 0.2
    MIN_IMAGES = 10
    SEQUENCES_PER_SUBJECT_CLASS = 5
    
    # Augmentation
    BRIGHTNESS = (0.8, 1.2)
    CONTRAST = (0.8, 1.2)
    SATURATION = (0.8, 1.2)
    HUE = (-0.1, 0.1)
    ROTATION = 10
    HFLIP_PROB = 0.5
    FRAME_DROP_PROB = 0.1
    
    # Training
    BATCH_SIZE = 16
    NUM_WORKERS = 4
    SEED = 42

# Set seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(Config.SEED)


class DatasetPreprocessor:
    """Preprocess and split State Farm dataset by subjects"""
    
    def __init__(self):
        self.cache_file = Config.CACHE_DIR / "subject_splits.json"
        Config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    def process(self):
        """Main preprocessing pipeline"""
        if self.cache_file.exists():
            logger.info("Loading cached subject splits")
            with open(self.cache_file, 'r') as f:
                return json.load(f)
        
        logger.info("Processing dataset from scratch")
        
        # Load metadata
        df = pd.read_csv(Config.DRIVER_CSV)
        logger.info(f"Loaded {len(df)} images from {df['subject'].nunique()} subjects")
        
        # Map to new classes
        df['new_class'] = df['classname'].map(Config.CLASS_MAPPING)
        
        # Group by subject and class
        subject_data = defaultdict(lambda: defaultdict(list))
        for _, row in df.iterrows():
            subject = row['subject']
            new_class = row['new_class']
            img_name = row['img']
            old_class = row['classname']
            img_path = Config.RAW_TRAIN_DIR / old_class / img_name
            
            if img_path.exists():
                subject_data[subject][new_class].append(str(img_path))
        
        # Filter subjects with sufficient images
        filtered_subjects = {}
        for subject, classes in subject_data.items():
            valid = True
            for cls in range(5):
                if len(classes.get(cls, [])) < Config.MIN_IMAGES:
                    valid = False
                    break
            if valid:
                filtered_subjects[subject] = dict(classes)
        
        logger.info(f"Subjects with sufficient images: {len(filtered_subjects)}")
        
        # Split subjects
        subjects = list(filtered_subjects.keys())
        random.shuffle(subjects)
        val_size = int(len(subjects) * Config.VAL_SPLIT)
        
        train_subjects = subjects[val_size:]
        val_subjects = subjects[:val_size]
        
        splits = {
            'train': {s: filtered_subjects[s] for s in train_subjects},
            'val': {s: filtered_subjects[s] for s in val_subjects}
        }
        
        logger.info(f"Train subjects: {len(train_subjects)}")
        logger.info(f"Val subjects: {len(val_subjects)}")
        
        # Save cache
        with open(self.cache_file, 'w') as f:
            json.dump(splits, f)
        
        return splits


class SequenceAugmentation:
    """Augmentation for image sequences"""
    
    def __init__(self, train=True):
        self.train = train
        
        if train:
            self.transform = T.Compose([
                T.Resize(Config.IMAGE_SIZE),
                T.ColorJitter(
                    brightness=Config.BRIGHTNESS,
                    contrast=Config.CONTRAST,
                    saturation=Config.SATURATION,
                    hue=Config.HUE
                ),
                T.RandomRotation(Config.ROTATION),
                T.RandomHorizontalFlip(Config.HFLIP_PROB),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            self.transform = T.Compose([
                T.Resize(Config.IMAGE_SIZE),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
    
    def __call__(self, img_paths):
        """
        Apply augmentation to sequence
        
        Args:
            img_paths: List of image paths
            
        Returns:
            sequence: Tensor of shape (T, C, H, W)
        """
        frames = []
        for path in img_paths:
            img = Image.open(path).convert('RGB')
            img_tensor = self.transform(img)
            frames.append(img_tensor)
        
        sequence = torch.stack(frames)  # (T, C, H, W)
        
        # Temporal augmentation: random frame dropout
        if self.train and random.random() < Config.FRAME_DROP_PROB:
            keep_indices = sorted(random.sample(
                range(len(frames)), 
                k=int(len(frames) * 0.9)
            ))
            while len(keep_indices) < Config.SEQUENCE_LENGTH:
                keep_indices.append(random.choice(keep_indices))
            sequence = sequence[keep_indices[:Config.SEQUENCE_LENGTH]]
        
        return sequence


class DriverDistractionDataset(Dataset):
    """
    Dataset for driver distraction detection
    Creates sequences from static images grouped by subject
    """
    
    def __init__(self, split='train'):
        """
        Args:
            split: 'train' or 'val'
        """
        self.split = split
        self.augmentation = SequenceAugmentation(train=(split == 'train'))
        
        # Load preprocessed data
        preprocessor = DatasetPreprocessor()
        splits = preprocessor.process()
        self.subject_data = splits[split]
        
        # Create sequence samples
        self.samples = self._create_samples()
        logger.info(f"{split} dataset: {len(self.samples)} sequences from {len(self.subject_data)} subjects")
    
    def _create_samples(self):
        """Create sequence samples from subject-class groups"""
        samples = []
        
        for subject, classes in self.subject_data.items():
            for cls, img_paths in classes.items():
                if len(img_paths) < Config.MIN_IMAGES:
                    continue
                
                # Create multiple sequences per subject-class
                for _ in range(Config.SEQUENCES_PER_SUBJECT_CLASS):
                    # Sample frames with replacement if needed
                    if len(img_paths) >= Config.SEQUENCE_LENGTH:
                        sequence_paths = random.sample(img_paths, Config.SEQUENCE_LENGTH)
                    else:
                        sequence_paths = random.choices(img_paths, k=Config.SEQUENCE_LENGTH)
                    
                    samples.append({
                        'subject': subject,
                        'class': cls,
                        'paths': sequence_paths
                    })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Get a sequence sample
        
        Returns:
            sequence: Tensor of shape (T, C, H, W)
            label: Class label
            subject: Subject ID
        """
        sample = self.samples[idx]
        
        # Load and augment sequence
        sequence = self.augmentation(sample['paths'])
        label = sample['class']
        subject = sample['subject']
        
        return sequence, label, subject


from torchvision.utils import save_image
from tqdm import tqdm

def save_sequences_as_images(split='train', output_dir='data/processed_sequences'):
    """
    Save preprocessed sequences as folders of .jpg frames locally.
    
    Args:
        split: 'train' or 'val'
        output_dir: Local directory where processed sequences will be saved
    """
    dataset = DriverDistractionDataset(split=split)
    output_dir = Path(output_dir) / split
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving {len(dataset)} {split} sequences as .jpg images to {output_dir}")

    # Function to unnormalize (reverse the normalization done in transforms)
    unnormalize = T.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

    for idx in tqdm(range(len(dataset))):
        sequence, label, subject = dataset[idx]

        # Create subject/class/sequence directories
        seq_dir = output_dir / f"subject_{subject}" / f"class_{label}" / f"seq_{idx:05d}"
        seq_dir.mkdir(parents=True, exist_ok=True)

        # Save each frame as .jpg
        for t, frame in enumerate(sequence):
            frame = unnormalize(frame).clamp(0, 1)
            save_image(frame, seq_dir / f"frame_{t:02d}.jpg")

    logger.info(f"Finished saving {split} sequences to {output_dir}")


def create_mixed_batch_sampler(dataset, batch_size, subjects_per_batch=4):
    """
    Create batches with mixed subjects
    Each batch contains sequences from different subjects
    
    Args:
        dataset: DriverDistractionDataset
        batch_size: Total batch size
        subjects_per_batch: Number of different subjects per batch
        
    Returns:
        List of batch indices
    """
    # Group samples by subject
    subject_indices = defaultdict(list)
    for idx, sample in enumerate(dataset.samples):
        subject_indices[sample['subject']].append(idx)
    
    subjects = list(subject_indices.keys())
    samples_per_subject = batch_size // subjects_per_batch
    
    batches = []
    while len(subjects) >= subjects_per_batch:
        # Sample subjects for this batch
        batch_subjects = random.sample(subjects, subjects_per_batch)
        batch_indices = []
        
        for subject in batch_subjects:
            indices = subject_indices[subject]
            # Sample sequences from this subject
            selected = random.sample(indices, min(samples_per_subject, len(indices)))
            batch_indices.extend(selected)
            
            # Remove used indices
            for idx in selected:
                subject_indices[subject].remove(idx)
            
            # Remove subject if exhausted
            if len(subject_indices[subject]) == 0:
                subjects.remove(subject)
        
        if len(batch_indices) > 0:
            batches.append(batch_indices)
    
    return batches


def get_dataloader(split='train', batch_size=None, shuffle=True, mixed_batch=True):
    """
    Create DataLoader with optional mixed batch sampling
    
    Args:
        split: 'train' or 'val'
        batch_size: Batch size (None uses config default)
        shuffle: Whether to shuffle
        mixed_batch: Use mixed subject batching strategy
        
    Returns:
        DataLoader instance
    """
    batch_size = batch_size or Config.BATCH_SIZE
    dataset = DriverDistractionDataset(split=split)
    
    if mixed_batch and split == 'train':
        batch_sampler_indices = create_mixed_batch_sampler(
            dataset, 
            batch_size,
            subjects_per_batch=4
        )
        
        # Flatten batch indices
        from torch.utils.data import BatchSampler, SequentialSampler
        
        class CustomBatchSampler:
            def __init__(self, batches):
                self.batches = batches
            
            def __iter__(self):
                for batch in self.batches:
                    yield batch
            
            def __len__(self):
                return len(self.batches)
        
        return DataLoader(
            dataset,
            batch_sampler=CustomBatchSampler(batch_sampler_indices),
            num_workers=Config.NUM_WORKERS,
            pin_memory=True
        )
    else:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True
        )


# Test dataset
if __name__ == "__main__":
    
    save_sequences_as_images('train', 'data/processed_sequences')
    save_sequences_as_images('val', 'data/processed_sequences')
    logger.info("Testing dataset pipeline")
    
    # Create dataloaders
    train_loader = get_dataloader('train', mixed_batch=True)
    val_loader = get_dataloader('val', mixed_batch=False)
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    
    # Test batch
    for sequences, labels, subjects in train_loader:
        logger.info(f"Batch shape: {sequences.shape}")  # (B, T, C, H, W)
        logger.info(f"Labels: {labels}")
        logger.info(f"Unique subjects: {len(set(subjects))}")
        break