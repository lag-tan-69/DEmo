"""
Configuration file for Driver Distraction Detection
Hyperparameters, paths, device settings, and training configuration
"""
import torch
from pathlib import Path
import os


class Config:
    """Main configuration class"""
    
    # ==================== Project Paths ====================
    PROJECT_ROOT = Path(__file__).parent
    DATA_ROOT = PROJECT_ROOT / "data"
    
    # Raw dataset paths
    RAW_TRAIN_DIR = Path("/home/tataadm/transport/Tana/Driver_phone_use_detection/imgs/train")
    DRIVER_CSV = Path("/home/tataadm/transport/Tana/Driver_phone_use_detection/driver_imgs_list.csv")
    
    # Processed data paths
    CACHE_DIR = DATA_ROOT / "cache"
    PROCESSED_SEQUENCES_DIR = DATA_ROOT / "processed_sequences"
    FEATURES_CACHE_DIR = DATA_ROOT / "features_cache"  # For pre-extracted features
    
    # Model checkpoints and outputs
    CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
    LOGS_DIR = PROJECT_ROOT / "logs"
    RESULTS_DIR = PROJECT_ROOT / "results"
    VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"
    
    # Create directories
    for dir_path in [CACHE_DIR, PROCESSED_SEQUENCES_DIR, FEATURES_CACHE_DIR, 
                     CHECKPOINT_DIR, LOGS_DIR, RESULTS_DIR, VISUALIZATIONS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    
    # ==================== Dataset Configuration ====================
    # Class mapping: State Farm 10 classes -> 4 classes
    # Original mapping had 5 classes, but we only need 4 for your project
    CLASS_MAPPING = {
        'c0': 0,  # safe driving -> safe (but we'll exclude this for 4-class problem)
        'c1': 0,  # texting - right
        'c2': 1,  # talking on phone - right  
        'c3': 0,  # texting - left
        'c4': 1,  # talking on phone - left
        'c5': 2,  # operating radio
        'c6': 2,  # drinking
        'c7': 2,  # reaching behind
        'c8': 2,  # hair and makeup
        'c9': 3   # talking to passenger
    }
    
    # For 4-class problem (your requirement):
    # 0: Holding phone and looking at screen (texting)
    # 1: Phone near ear and speaking (calling)
    # 2: Head turning and looking at phone placed close by (distracted)
    # 3: Messaging in phone (similar to texting but more explicit)
    
    CLASS_NAMES = [
        'holding_phone_looking',  # c1, c3
        'phone_near_ear',         # c2, c4
        'head_turning_distracted', # c5, c6, c7, c8
        'messaging'               # c9 (or separate from c1/c3 if needed)
    ]
    
    NUM_CLASSES = 4
    
    # Dataset splits
    VAL_SPLIT = 0.2
    TEST_SPLIT = 0.0  # No separate test set, use validation
    
    # Sequence parameters
    SEQUENCE_LENGTH = 30  # 30 frames per sequence (~1 second at 30fps)
    IMAGE_SIZE = (224, 224)  # Input size for models
    MIN_IMAGES_PER_CLASS = 10  # Minimum images per subject-class
    SEQUENCES_PER_SUBJECT_CLASS = 5  # Number of sequences to generate per subject-class
    
    
    # ==================== Model Architecture ====================
    # Feature extractors
    CONVNEXT_PRETRAINED = True
    CONVNEXT_FREEZE_BACKBONE = False  # Set True to freeze ConvNeXt during initial training
    
    YOLO_MODEL_PATH = "yolo11n.pt"  # YOLO11 nano for speed
    YOLO_PHONE_CLASS_ID = 67  # COCO dataset phone class ID
    
    MEDIAPIPE_MODEL_COMPLEXITY = 1  # 0: Lite, 1: Full, 2: Heavy
    MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.5
    MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5
    
    # LSTM configurations
    SPATIAL_LSTM_HIDDEN = 256
    SPATIAL_LSTM_LAYERS = 2
    
    GEOMETRIC_LSTM_HIDDEN = 128
    GEOMETRIC_LSTM_LAYERS = 2
    
    PHONE_LSTM_HIDDEN = 64
    PHONE_LSTM_LAYERS = 1
    
    LSTM_DROPOUT = 0.3
    
    # Attention configurations
    ATTENTION_NUM_HEADS = 4
    ATTENTION_DROPOUT = 0.1
    
    # Classifier configurations
    CLASSIFIER_DROPOUT = [0.5, 0.4, 0.3]  # Progressive dropout
    CLASSIFIER_HIDDEN_DIMS = [512, 256]
    
    
    # ==================== Training Configuration ====================
    # Training hyperparameters
    EPOCHS = 100
    BATCH_SIZE = 8  # Reduced from 16 due to multi-modal complexity
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # Learning rate scheduler
    LR_SCHEDULER = "cosine"  # Options: "cosine", "step", "plateau", "none"
    LR_STEP_SIZE = 10  # For StepLR
    LR_GAMMA = 0.1  # For StepLR
    LR_MIN = 1e-6  # For CosineAnnealingLR
    LR_PATIENCE = 5  # For ReduceLROnPlateau
    
    # Optimizer
    OPTIMIZER = "adamw"  # Options: "adam", "adamw", "sgd"
    BETAS = (0.9, 0.999)
    MOMENTUM = 0.9  # For SGD
    
    # Loss function
    LOSS_FUNCTION = "cross_entropy"  # Options: "cross_entropy", "focal_loss", "label_smoothing"
    LABEL_SMOOTHING = 0.1
    FOCAL_LOSS_ALPHA = 0.25
    FOCAL_LOSS_GAMMA = 2.0
    
    # Class weights (if imbalanced dataset)
    USE_CLASS_WEIGHTS = True
    CLASS_WEIGHTS = None  # Will be computed from dataset if None
    
    # Gradient clipping
    CLIP_GRAD_NORM = 1.0
    
    # Mixed precision training
    USE_AMP = True  # Automatic Mixed Precision
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 15
    EARLY_STOPPING_MIN_DELTA = 0.001
    
    
    # ==================== Data Augmentation ====================
    # Image augmentations (for training)
    BRIGHTNESS = (0.8, 1.2)
    CONTRAST = (0.8, 1.2)
    SATURATION = (0.8, 1.2)
    HUE = (-0.1, 0.1)
    ROTATION = 10
    HFLIP_PROB = 0.5
    
    # Temporal augmentations
    FRAME_DROP_PROB = 0.1
    TEMPORAL_SHIFT_PROB = 0.2  # Randomly shift sequence start
    TEMPORAL_REVERSE_PROB = 0.1  # Reverse sequence
    
    # Normalization (ImageNet statistics)
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    
    
    # ==================== Data Loading ====================
    NUM_WORKERS = 4
    PIN_MEMORY = True
    PERSISTENT_WORKERS = True if NUM_WORKERS > 0 else False
    PREFETCH_FACTOR = 2 if NUM_WORKERS > 0 else None
    
    # Mixed batch sampling
    USE_MIXED_BATCH_SAMPLING = True
    SUBJECTS_PER_BATCH = 4
    
    
    # ==================== Validation & Evaluation ====================
    # Validation frequency
    VAL_EVERY_N_EPOCHS = 1
    SAVE_BEST_ONLY = True
    
    # Metrics to track
    METRICS = ['accuracy', 'precision', 'recall', 'f1', 'confusion_matrix']
    AVERAGE_METRIC = 'weighted'  # For precision, recall, F1
    
    # Evaluation
    TEST_TIME_AUGMENTATION = False
    TTA_NUM_AUGMENTS = 5
    
    
    # ==================== Checkpointing ====================
    SAVE_CHECKPOINT_EVERY_N_EPOCHS = 5
    KEEP_LAST_N_CHECKPOINTS = 3
    CHECKPOINT_METRIC = "val_f1"  # Metric to track for best model
    CHECKPOINT_MODE = "max"  # "max" or "min"
    
    
    # ==================== Logging & Monitoring ====================
    # Logging configuration
    LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
    LOG_TO_FILE = True
    LOG_TO_TENSORBOARD = True
    LOG_TO_WANDB = False  # Weights & Biases integration
    
    # Weights & Biases config (if enabled)
    WANDB_PROJECT = "driver-distraction-detection"
    WANDB_ENTITY = None  # Your wandb username/team
    WANDB_RUN_NAME = None  # Will be auto-generated if None
    
    # TensorBoard
    TENSORBOARD_LOG_DIR = LOGS_DIR / "tensorboard"
    
    # Print frequency
    PRINT_FREQ = 10  # Print every N batches
    
    # Log predictions
    LOG_PREDICTIONS = True
    NUM_PREDICTIONS_TO_LOG = 4  # Number of sample predictions to log
    
    
    # ==================== Device Configuration ====================
    # Automatic device selection
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_GPUS = torch.cuda.device_count()
    
    # Multi-GPU training
    USE_DATA_PARALLEL = False  # Set True if multiple GPUs available
    GPU_IDS = [0]  # List of GPU IDs to use
    
    # CUDA optimizations
    CUDNN_BENCHMARK = True if torch.cuda.is_available() else False
    CUDNN_DETERMINISTIC = False  # Set True for reproducibility (slower)
    
    
    # ==================== Reproducibility ====================
    SEED = 42
    DETERMINISTIC = False  # Full determinism (slower training)
    
    
    # ==================== Feature Extraction (Optional) ====================
    # Pre-extract and cache features for faster training
    USE_CACHED_FEATURES = False  # Set True to use pre-extracted features
    EXTRACT_FEATURES_ONLY = False  # Set True to only extract and cache features
    
    # Feature cache settings
    CACHE_SPATIAL_FEATURES = True
    CACHE_GEOMETRIC_FEATURES = True
    CACHE_PHONE_FEATURES = True
    
    
    # ==================== Inference Configuration ====================
    INFERENCE_BATCH_SIZE = 1
    INFERENCE_DEVICE = DEVICE
    CONFIDENCE_THRESHOLD = 0.5
    
    
    # ==================== Experiment Tracking ====================
    EXPERIMENT_NAME = "convnext_mediapipe_yolo_bilstm"
    EXPERIMENT_VERSION = "v1.0"
    EXPERIMENT_DESCRIPTION = """
    Multi-modal driver distraction detection using:
    - ConvNeXt-Tiny for spatial features
    - MediaPipe Holistic for geometric features
    - YOLO11n for phone detection
    - Bi-LSTM for temporal modeling
    - Cross-modal attention fusion
    """
    
    
    # ==================== Model Variants (for experimentation) ====================
    # Model architecture variants
    MODEL_VARIANTS = {
        'base': {
            'spatial_lstm_hidden': 256,
            'geometric_lstm_hidden': 128,
            'phone_lstm_hidden': 64,
        },
        'lightweight': {
            'spatial_lstm_hidden': 128,
            'geometric_lstm_hidden': 64,
            'phone_lstm_hidden': 32,
        },
        'heavy': {
            'spatial_lstm_hidden': 512,
            'geometric_lstm_hidden': 256,
            'phone_lstm_hidden': 128,
        }
    }
    
    ACTIVE_MODEL_VARIANT = 'base'
    
    
    # ==================== Debug Mode ====================
    DEBUG = False  # Enable debug mode for development
    DEBUG_NUM_BATCHES = 5  # Only process N batches in debug mode
    DEBUG_NUM_EPOCHS = 2  # Only train N epochs in debug mode
    
    
    @classmethod
    def get_model_config(cls):
        """Get model architecture configuration"""
        variant = cls.MODEL_VARIANTS[cls.ACTIVE_MODEL_VARIANT]
        return {
            'num_classes': cls.NUM_CLASSES,
            'freeze_backbone': cls.CONVNEXT_FREEZE_BACKBONE,
            'spatial_lstm_hidden': variant['spatial_lstm_hidden'],
            'geometric_lstm_hidden': variant['geometric_lstm_hidden'],
            'phone_lstm_hidden': variant['phone_lstm_hidden'],
            'lstm_dropout': cls.LSTM_DROPOUT,
            'attention_num_heads': cls.ATTENTION_NUM_HEADS,
            'attention_dropout': cls.ATTENTION_DROPOUT,
        }
    
    @classmethod
    def get_optimizer_config(cls):
        """Get optimizer configuration"""
        return {
            'lr': cls.LEARNING_RATE,
            'weight_decay': cls.WEIGHT_DECAY,
            'betas': cls.BETAS if cls.OPTIMIZER in ['adam', 'adamw'] else None,
            'momentum': cls.MOMENTUM if cls.OPTIMIZER == 'sgd' else None,
        }
    
    @classmethod
    def get_scheduler_config(cls):
        """Get learning rate scheduler configuration"""
        return {
            'scheduler_type': cls.LR_SCHEDULER,
            'step_size': cls.LR_STEP_SIZE,
            'gamma': cls.LR_GAMMA,
            'min_lr': cls.LR_MIN,
            'patience': cls.LR_PATIENCE,
        }
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("=" * 80)
        print(f"Experiment: {cls.EXPERIMENT_NAME} - {cls.EXPERIMENT_VERSION}")
        print("=" * 80)
        print(f"Device: {cls.DEVICE} (GPUs: {cls.NUM_GPUS})")
        print(f"Batch Size: {cls.BATCH_SIZE}")
        print(f"Learning Rate: {cls.LEARNING_RATE}")
        print(f"Epochs: {cls.EPOCHS}")
        print(f"Sequence Length: {cls.SEQUENCE_LENGTH}")
        print(f"Number of Classes: {cls.NUM_CLASSES}")
        print(f"Model Variant: {cls.ACTIVE_MODEL_VARIANT}")
        print(f"Mixed Precision: {cls.USE_AMP}")
        print(f"Debug Mode: {cls.DEBUG}")
        print("=" * 80)
    
    @classmethod
    def update_from_args(cls, args):
        """Update config from command line arguments"""
        for key, value in vars(args).items():
            if hasattr(cls, key.upper()):
                setattr(cls, key.upper(), value)


# Convenience function
def get_config():
    """Get configuration instance"""
    return Config


if __name__ == "__main__":
    # Test configuration
    config = Config()
    config.print_config()
    
    print("\nModel Config:")
    print(config.get_model_config())
    
    print("\nOptimizer Config:")
    print(config.get_optimizer_config())
    
    print("\nScheduler Config:")
    print(config.get_scheduler_config())