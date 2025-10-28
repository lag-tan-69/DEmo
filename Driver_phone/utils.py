"""
Utility functions for Driver Distraction Detection
Includes: logging, metrics, visualizations, augmentations, inference helpers
"""
import os
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
import cv2
from PIL import Image
import json

from config import Config

# Setup logger
logger = logging.getLogger(__name__)


# ==================== Reproducibility ====================

def set_seed(seed=42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if Config.CUDNN_DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = Config.CUDNN_BENCHMARK
    
    logger.info(f"Random seed set to {seed}")


# ==================== Model Utilities ====================

def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in model
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model: nn.Module) -> float:
    """
    Get model size in MB
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def print_model_summary(model: nn.Module):
    """
    Print model architecture summary
    
    Args:
        model: PyTorch model
    """
    logger.info("=" * 80)
    logger.info("Model Architecture Summary")
    logger.info("=" * 80)
    
    total_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        if param.requires_grad:
            trainable_params += num_params
    
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Non-trainable parameters: {total_params - trainable_params:,}")
    logger.info(f"Model size: {get_model_size(model):.2f} MB")
    logger.info("=" * 80)


# ==================== Metrics & Evaluation ====================

def compute_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """
    Compute per-class accuracy
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        num_classes: Number of classes
        
    Returns:
        Array of per-class accuracies
    """
    class_accuracy = np.zeros(num_classes)
    
    for cls in range(num_classes):
        mask = y_true == cls
        if mask.sum() > 0:
            class_accuracy[cls] = (y_pred[mask] == y_true[mask]).sum() / mask.sum()
    
    return class_accuracy


def plot_confusion_matrix(cm: np.ndarray, 
                         class_names: List[str], 
                         save_path: Optional[Path] = None,
                         normalize: bool = False,
                         title: str = 'Confusion Matrix'):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save figure
        normalize: Whether to normalize values
        title: Plot title
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_history(train_history: List[Dict], 
                          val_history: List[Dict],
                          save_dir: Optional[Path] = None):
    """
    Plot training history (loss, accuracy, F1)
    
    Args:
        train_history: List of training metrics per epoch
        val_history: List of validation metrics per epoch
        save_dir: Directory to save plots
    """
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_to_plot = ['loss', 'accuracy', 'f1']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        
        # Extract metric values
        train_values = [h[metric] for h in train_history]
        val_values = [h[metric] for h in val_history]
        
        epochs_train = range(1, len(train_values) + 1)
        epochs_val = range(1, len(val_values) + 1)
        
        ax.plot(epochs_train, train_values, 'b-', label='Train', linewidth=2)
        ax.plot(epochs_val, val_values, 'r-', label='Validation', linewidth=2)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'{metric.capitalize()} over Epochs')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        save_path = save_dir / 'training_history.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_per_class_metrics(metrics: Dict, 
                           class_names: List[str],
                           save_path: Optional[Path] = None):
    """
    Plot per-class precision, recall, F1 scores
    
    Args:
        metrics: Dictionary with per_class metrics
        class_names: List of class names
        save_path: Path to save figure
    """
    per_class = metrics['per_class']
    
    x = np.arange(len(class_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.bar(x - width, per_class['precision'], width, label='Precision', alpha=0.8)
    ax.bar(x, per_class['recall'], width, label='Recall', alpha=0.8)
    ax.bar(x + width, per_class['f1'], width, label='F1 Score', alpha=0.8)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Score')
    ax.set_title('Per-Class Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Per-class metrics plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_class_distribution(labels: np.ndarray, 
                            class_names: List[str],
                            save_path: Optional[Path] = None,
                            title: str = 'Class Distribution'):
    """
    Plot class distribution bar chart
    
    Args:
        labels: Array of class labels
        class_names: List of class names
        save_path: Path to save figure
        title: Plot title
    """
    unique, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    plt.bar(class_names, counts, alpha=0.8, color='steelblue')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    
    # Add count labels on bars
    for i, count in enumerate(counts):
        plt.text(i, count + max(counts) * 0.01, str(count), 
                ha='center', va='bottom', fontweight='bold')
    
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Class distribution plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def save_classification_report(y_true: np.ndarray, 
                               y_pred: np.ndarray,
                               class_names: List[str],
                               save_path: Path):
    """
    Save sklearn classification report to file
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save report
    """
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    
    with open(save_path, 'w') as f:
        f.write("Classification Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(report)
    
    logger.info(f"Classification report saved to {save_path}")


# ==================== Visualization ====================

def visualize_predictions(sequences: torch.Tensor,
                         labels: torch.Tensor,
                         predictions: torch.Tensor,
                         class_names: List[str],
                         num_samples: int = 4,
                         save_path: Optional[Path] = None):
    """
    Visualize sample predictions with sequence frames
    
    Args:
        sequences: Batch of sequences (B, T, C, H, W)
        labels: True labels (B,)
        predictions: Predicted labels (B,)
        class_names: List of class names
        num_samples: Number of samples to visualize
        save_path: Path to save figure
    """
    num_samples = min(num_samples, sequences.size(0))
    
    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    sequences = sequences * std + mean
    sequences = torch.clamp(sequences, 0, 1)
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        true_label = class_names[labels[i]]
        pred_label = class_names[predictions[i]]
        is_correct = labels[i] == predictions[i]
        
        # Select 4 frames from sequence
        T = sequences.size(1)
        frame_indices = [0, T // 3, 2 * T // 3, T - 1]
        
        for j, frame_idx in enumerate(frame_indices):
            ax = axes[i, j]
            frame = sequences[i, frame_idx].permute(1, 2, 0).cpu().numpy()
            ax.imshow(frame)
            ax.axis('off')
            
            if j == 0:
                color = 'green' if is_correct else 'red'
                ax.set_title(f"True: {true_label}\nPred: {pred_label}", 
                           color=color, fontweight='bold')
            else:
                ax.set_title(f"Frame {frame_idx}")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Predictions visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_attention_weights(attention_weights: torch.Tensor,
                               sequence_length: int,
                               save_path: Optional[Path] = None):
    """
    Visualize temporal attention weights
    
    Args:
        attention_weights: Attention weights (B, T, 1) or (B, T)
        sequence_length: Length of sequence
        save_path: Path to save figure
    """
    if attention_weights.dim() == 3:
        attention_weights = attention_weights.squeeze(-1)
    
    attention_weights = attention_weights.cpu().numpy()
    
    num_samples = min(4, attention_weights.shape[0])
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(12, 3 * num_samples))
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        ax = axes[i]
        weights = attention_weights[i]
        
        ax.bar(range(sequence_length), weights, alpha=0.7, color='steelblue')
        ax.set_xlabel('Frame Index')
        ax.set_ylabel('Attention Weight')
        ax.set_title(f'Sample {i + 1}: Temporal Attention Weights')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Attention weights visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


# ==================== Checkpoint Management ====================

def save_checkpoint(model: nn.Module,
                   optimizer: torch.optim.Optimizer,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
                   epoch: int,
                   metrics: Dict,
                   save_path: Path,
                   scaler: Optional[torch.cuda.amp.GradScaler] = None):
    """
    Save training checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        epoch: Current epoch
        metrics: Dictionary of metrics
        save_path: Path to save checkpoint
        scaler: GradScaler for mixed precision
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict() if scaler else None,
        'metrics': metrics,
        'config': {
            'num_classes': Config.NUM_CLASSES,
            'class_names': Config.CLASS_NAMES,
            'learning_rate': Config.LEARNING_RATE,
            'batch_size': Config.BATCH_SIZE,
        }
    }
    
    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved to {save_path}")


def load_checkpoint(model: nn.Module,
                   checkpoint_path: Path,
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                   scaler: Optional[torch.cuda.amp.GradScaler] = None,
                   device: torch.device = None) -> Dict:
    """
    Load training checkpoint
    
    Args:
        model: PyTorch model
        checkpoint_path: Path to checkpoint
        optimizer: Optimizer (optional)
        scheduler: Learning rate scheduler (optional)
        scaler: GradScaler for mixed precision (optional)
        device: Device to load checkpoint to
        
    Returns:
        Dictionary with checkpoint info
    """
    if device is None:
        device = Config.DEVICE
    
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    if scaler and checkpoint.get('scaler_state_dict'):
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    logger.info(f"Checkpoint loaded: epoch {checkpoint['epoch']}")
    
    return checkpoint


def get_latest_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    """
    Get path to latest checkpoint in directory
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        
    Returns:
        Path to latest checkpoint or None
    """
    checkpoints = list(checkpoint_dir.glob('checkpoint_epoch_*.pth'))
    
    if not checkpoints:
        return None
    
    # Sort by epoch number
    checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
    
    return checkpoints[-1]


def cleanup_old_checkpoints(checkpoint_dir: Path, keep_n: int = 3):
    """
    Remove old checkpoints, keeping only the N most recent
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        keep_n: Number of checkpoints to keep
    """
    checkpoints = list(checkpoint_dir.glob('checkpoint_epoch_*.pth'))
    
    if len(checkpoints) <= keep_n:
        return
    
    # Sort by epoch number
    checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
    
    # Remove oldest checkpoints
    for checkpoint in checkpoints[:-keep_n]:
        checkpoint.unlink()
        logger.info(f"Removed old checkpoint: {checkpoint}")


# ==================== Inference Helpers ====================

def predict_single_sequence(model: nn.Module,
                           features_dict: Dict[str, torch.Tensor],
                           device: torch.device = None) -> Tuple[int, torch.Tensor]:
    """
    Predict class for single sequence
    
    Args:
        model: PyTorch model
        features_dict: Dictionary with pre-extracted features
        device: Device to run inference on
        
    Returns:
        Tuple of (predicted_class, probabilities)
    """
    if device is None:
        device = Config.DEVICE
    
    model.eval()
    
    # Move features to device and add batch dimension if needed
    for key in features_dict:
        if features_dict[key].dim() == 2:
            features_dict[key] = features_dict[key].unsqueeze(0)
        features_dict[key] = features_dict[key].to(device)
    
    with torch.no_grad():
        logits = model(features_dict)
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
    
    return predicted_class, probabilities.cpu()


def predict_batch(model: nn.Module,
                 dataloader: torch.utils.data.DataLoader,
                 device: torch.device = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predict classes for entire dataloader
    
    Args:
        model: PyTorch model
        dataloader: DataLoader with features
        device: Device to run inference on
        
    Returns:
        Tuple of (predictions, targets, probabilities)
    """
    if device is None:
        device = Config.DEVICE
    
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for features_dict, labels, _ in dataloader:
            # Move to device
            for key in features_dict:
                features_dict[key] = features_dict[key].to(device)
            
            # Forward pass
            logits = model(features_dict)
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(labels.numpy())
            all_probabilities.append(probabilities.cpu().numpy())
    
    predictions = np.concatenate(all_predictions)
    targets = np.concatenate(all_targets)
    probabilities = np.concatenate(all_probabilities)
    
    return predictions, targets, probabilities


# ==================== Logging Utilities ====================

def setup_logging(log_dir: Path, log_file: str = 'training.log'):
    """
    Setup logging configuration
    
    Args:
        log_dir: Directory for log files
        log_file: Name of log file
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_file
    
    logging.basicConfig(
        level=getattr(logging, Config.LOG_LEVEL),
        format='[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path)
        ]
    )
    
    logger.info(f"Logging initialized: {log_path}")


def log_experiment_config(config_dict: Dict, save_path: Path):
    """
    Save experiment configuration to JSON
    
    Args:
        config_dict: Dictionary of configuration parameters
        save_path: Path to save JSON file
    """
    with open(save_path, 'w') as f:
        json.dump(config_dict, f, indent=2, default=str)
    
    logger.info(f"Experiment configuration saved to {save_path}")


# ==================== Data Analysis ====================

def analyze_dataset_statistics(dataloader: torch.utils.data.DataLoader,
                               class_names: List[str],
                               save_dir: Optional[Path] = None):
    """
    Analyze and visualize dataset statistics
    
    Args:
        dataloader: DataLoader to analyze
        class_names: List of class names
        save_dir: Directory to save analysis results
    """
    logger.info("Analyzing dataset statistics")
    
    all_labels = []
    num_samples = 0
    
    for _, labels, _ in dataloader:
        all_labels.extend(labels.numpy())
        num_samples += len(labels)
    
    all_labels = np.array(all_labels)
    
    # Class distribution
    unique, counts = np.unique(all_labels, return_counts=True)
    
    logger.info(f"Total samples: {num_samples}")
    logger.info("Class distribution:")
    for cls, count in zip(unique, counts):
        percentage = (count / num_samples) * 100
        logger.info(f"  {class_names[cls]}: {count} ({percentage:.2f}%)")
    
    # Plot distribution
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        plot_class_distribution(
            all_labels, 
            class_names,
            save_path=save_dir / 'class_distribution.png'
        )
    
    return {
        'total_samples': num_samples,
        'class_counts': dict(zip(class_names, counts)),
        'class_distribution': counts / num_samples
    }


# ==================== Test ====================

if __name__ == "__main__":
    # Test utility functions
    logger.info("Testing utility functions")
    
    # Test seed setting
    set_seed(42)