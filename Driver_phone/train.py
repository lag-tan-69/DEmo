"""
Complete training pipeline for Driver Distraction Detection
Handles training, validation, checkpointing, metrics, and logging
Uses pre-cached features for fast training
"""
import os
import time
import logging
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm
import json
import shutil

# Import project modules
from config import Config
from preprocessing.extract_features import (
    get_cached_dataloader, 
    extract_all_features,
    FeatureExtractor
)
from models.model import DriverDistractionModel, count_parameters

# Setup logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Config.LOGS_DIR / 'training.log') if Config.LOG_TO_FILE else logging.NullHandler()
    ]
)
logger = logging.getLogger(__name__)


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping handler"""
    def __init__(self, patience=15, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'max':
            if score < self.best_score + self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        else:
            if score > self.best_score - self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        
        return self.early_stop


class MetricsTracker:
    """Track and compute classification metrics"""
    def __init__(self, num_classes, class_names):
        self.num_classes = num_classes
        self.class_names = class_names
        self.reset()
    
    def reset(self):
        self.predictions = []
        self.targets = []
    
    def update(self, preds, targets):
        self.predictions.extend(preds.cpu().numpy())
        self.targets.extend(targets.cpu().numpy())
    
    def compute(self):
        preds = np.array(self.predictions)
        targets = np.array(self.targets)
        
        # Overall metrics
        accuracy = accuracy_score(targets, preds)
        precision, recall, f1, support = precision_recall_fscore_support(
            targets, preds, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
            targets, preds, average=None, zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(targets, preds)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'per_class': {
                'precision': precision_per_class,
                'recall': recall_per_class,
                'f1': f1_per_class,
                'support': support_per_class
            }
        }
        
        return metrics


class CachedFeatureModel(nn.Module):
    """
    Model that operates on pre-cached features
    Skips feature extraction layers and only runs LSTM + Fusion + Classifier
    """
    def __init__(self, num_classes=5):
        super().__init__()
        
        # Import LSTM and fusion modules from full model
        from models.model import BiLSTMTemporalModel, CrossModalAttention, TemporalAttentionPooling
        
        # Stream 1: Spatial features LSTM (input: 768-dim)
        self.spatial_lstm = BiLSTMTemporalModel(
            input_dim=768,
            hidden_dim=Config.SPATIAL_LSTM_HIDDEN,
            num_layers=Config.SPATIAL_LSTM_LAYERS,
            dropout=Config.LSTM_DROPOUT
        )
        
        # Stream 2: Geometric features LSTM (input: 256-dim)
        self.geometric_lstm = BiLSTMTemporalModel(
            input_dim=256,
            hidden_dim=Config.GEOMETRIC_LSTM_HIDDEN,
            num_layers=Config.GEOMETRIC_LSTM_LAYERS,
            dropout=Config.LSTM_DROPOUT
        )
        
        # Stream 3: Phone detection LSTM (input: 128-dim)
        self.phone_lstm = BiLSTMTemporalModel(
            input_dim=128,
            hidden_dim=Config.PHONE_LSTM_HIDDEN,
            num_layers=Config.PHONE_LSTM_LAYERS,
            dropout=Config.LSTM_DROPOUT
        )
        
        # Fusion
        fusion_dim = (Config.SPATIAL_LSTM_HIDDEN * 2 + 
                     Config.GEOMETRIC_LSTM_HIDDEN * 2 + 
                     Config.PHONE_LSTM_HIDDEN * 2)
        
        self.cross_modal_attention = CrossModalAttention(
            embed_dim=fusion_dim,
            num_heads=Config.ATTENTION_NUM_HEADS,
            dropout=Config.ATTENTION_DROPOUT
        )
        
        self.temporal_pooling = TemporalAttentionPooling(fusion_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(Config.CLASSIFIER_DROPOUT[0]),
            nn.Linear(fusion_dim, Config.CLASSIFIER_HIDDEN_DIMS[0]),
            nn.ReLU(),
            nn.BatchNorm1d(Config.CLASSIFIER_HIDDEN_DIMS[0]),
            nn.Dropout(Config.CLASSIFIER_DROPOUT[1]),
            nn.Linear(Config.CLASSIFIER_HIDDEN_DIMS[0], Config.CLASSIFIER_HIDDEN_DIMS[1]),
            nn.ReLU(),
            nn.BatchNorm1d(Config.CLASSIFIER_HIDDEN_DIMS[1]),
            nn.Dropout(Config.CLASSIFIER_DROPOUT[2]),
            nn.Linear(Config.CLASSIFIER_HIDDEN_DIMS[1], num_classes)
        )
    
    def forward(self, features_dict):
        """
        Args:
            features_dict: Dict with 'spatial', 'geometric', 'phone' features
                Each of shape (B, T, feature_dim)
        Returns:
            logits: (B, num_classes)
        """
        spatial_features = features_dict['spatial']
        geometric_features = features_dict['geometric']
        phone_features = features_dict['phone']
        
        # Temporal modeling per stream
        spatial_temporal = self.spatial_lstm(spatial_features)
        geometric_temporal = self.geometric_lstm(geometric_features)
        phone_temporal = self.phone_lstm(phone_features)
        
        # Concatenate streams
        fused = torch.cat([spatial_temporal, geometric_temporal, phone_temporal], dim=-1)
        
        # Cross-modal attention
        fused = self.cross_modal_attention(fused)
        
        # Temporal attention pooling
        pooled = self.temporal_pooling(fused)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits


class Trainer:
    """Main training class"""
    def __init__(self):
        self.device = Config.DEVICE
        self.num_classes = Config.NUM_CLASSES
        self.class_names = Config.CLASS_NAMES
        
        # Setup directories
        self.checkpoint_dir = Config.CHECKPOINT_DIR
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        logger.info("Initializing model for cached features")
        self.model = CachedFeatureModel(num_classes=self.num_classes).to(self.device)
        
        num_params = count_parameters(self.model)
        logger.info(f"Model initialized with {num_params:,} trainable parameters")
        
        # Compute class weights if enabled
        self.class_weights = None
        if Config.USE_CLASS_WEIGHTS:
            self.class_weights = self._compute_class_weights()
            logger.info(f"Class weights: {self.class_weights}")
        
        # Loss function
        if Config.LOSS_FUNCTION == 'cross_entropy':
            self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        elif Config.LOSS_FUNCTION == 'label_smoothing':
            self.criterion = nn.CrossEntropyLoss(
                weight=self.class_weights,
                label_smoothing=Config.LABEL_SMOOTHING
            )
        else:
            self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        
        # Optimizer
        if Config.OPTIMIZER == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=Config.LEARNING_RATE,
                weight_decay=Config.WEIGHT_DECAY,
                betas=Config.BETAS
            )
        elif Config.OPTIMIZER == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=Config.LEARNING_RATE,
                weight_decay=Config.WEIGHT_DECAY,
                betas=Config.BETAS
            )
        elif Config.OPTIMIZER == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=Config.LEARNING_RATE,
                weight_decay=Config.WEIGHT_DECAY,
                momentum=Config.MOMENTUM
            )
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision scaler
        self.scaler = GradScaler() if Config.USE_AMP else None
        
        # TensorBoard writer
        self.writer = None
        if Config.LOG_TO_TENSORBOARD:
            self.writer = SummaryWriter(log_dir=Config.TENSORBOARD_LOG_DIR)
            logger.info(f"TensorBoard logging to {Config.TENSORBOARD_LOG_DIR}")
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=Config.EARLY_STOPPING_PATIENCE,
            min_delta=Config.EARLY_STOPPING_MIN_DELTA,
            mode=Config.CHECKPOINT_MODE
        )
        
        # Tracking variables
        self.current_epoch = 0
        self.best_metric = -float('inf') if Config.CHECKPOINT_MODE == 'max' else float('inf')
        self.train_history = []
        self.val_history = []
    
    def _compute_class_weights(self):
        """Compute class weights from training data"""
        logger.info("Computing class weights from training data")
        
        try:
            # Load training labels
            from preprocessing.extract_features import CachedFeaturesDataset
            train_dataset = CachedFeaturesDataset(split='train')
            labels = train_dataset.labels
            
            # Count samples per class
            class_counts = np.bincount(labels, minlength=self.num_classes)
            total_samples = len(labels)
            
            # Compute weights: inverse frequency
            weights = total_samples / (self.num_classes * class_counts + 1e-6)
            
            # Normalize weights
            weights = weights / weights.sum() * self.num_classes
            
            logger.info(f"Class distribution: {class_counts}")
            logger.info(f"Computed weights: {weights}")
            
            return torch.FloatTensor(weights).to(self.device)
        
        except Exception as e:
            logger.warning(f"Failed to compute class weights: {e}")
            return None
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        if Config.LR_SCHEDULER == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=Config.EPOCHS,
                eta_min=Config.LR_MIN
            )
        elif Config.LR_SCHEDULER == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=Config.LR_STEP_SIZE,
                gamma=Config.LR_GAMMA
            )
        elif Config.LR_SCHEDULER == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=Config.CHECKPOINT_MODE,
                factor=Config.LR_GAMMA,
                patience=Config.LR_PATIENCE,
                verbose=True
            )
        else:
            scheduler = None
        
        return scheduler
    
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        
        losses = AverageMeter()
        metrics_tracker = MetricsTracker(self.num_classes, self.class_names)
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{Config.EPOCHS} [Train]")
        
        for batch_idx, (features_dict, labels, subjects) in enumerate(pbar):
            # Move to device
            for key in features_dict:
                features_dict[key] = features_dict[key].to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            if Config.USE_AMP:
                with autocast():
                    logits = self.model(features_dict)
                    loss = self.criterion(logits, labels)
            else:
                logits = self.model(features_dict)
                loss = self.criterion(logits, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if Config.USE_AMP:
                self.scaler.scale(loss).backward()
                if Config.CLIP_GRAD_NORM > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), Config.CLIP_GRAD_NORM)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if Config.CLIP_GRAD_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), Config.CLIP_GRAD_NORM)
                self.optimizer.step()
            
            # Update metrics
            losses.update(loss.item(), labels.size(0))
            preds = torch.argmax(logits, dim=1)
            metrics_tracker.update(preds, labels)
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{losses.avg:.4f}'})
            
            # Debug mode: limit batches
            if Config.DEBUG and batch_idx >= Config.DEBUG_NUM_BATCHES:
                break
        
        # Compute metrics
        metrics = metrics_tracker.compute()
        metrics['loss'] = losses.avg
        
        return metrics
    
    def validate(self, val_loader, epoch):
        """Validate the model"""
        self.model.eval()
        
        losses = AverageMeter()
        metrics_tracker = MetricsTracker(self.num_classes, self.class_names)
        
        pbar = tqdm(val_loader, desc=f"Epoch {epoch}/{Config.EPOCHS} [Val]")
        
        with torch.no_grad():
            for batch_idx, (features_dict, labels, subjects) in enumerate(pbar):
                # Move to device
                for key in features_dict:
                    features_dict[key] = features_dict[key].to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                if Config.USE_AMP:
                    with autocast():
                        logits = self.model(features_dict)
                        loss = self.criterion(logits, labels)
                else:
                    logits = self.model(features_dict)
                    loss = self.criterion(logits, labels)
                
                # Update metrics
                losses.update(loss.item(), labels.size(0))
                preds = torch.argmax(logits, dim=1)
                metrics_tracker.update(preds, labels)
                
                # Update progress bar
                pbar.set_postfix({'loss': f'{losses.avg:.4f}'})
                
                # Debug mode: limit batches
                if Config.DEBUG and batch_idx >= Config.DEBUG_NUM_BATCHES:
                    break
        
        # Compute metrics
        metrics = metrics_tracker.compute()
        metrics['loss'] = losses.avg
        
        return metrics
    
    def log_metrics(self, metrics, split, epoch):
        """Log metrics to console and tensorboard"""
        logger.info(f"[{split.upper()}] Epoch {epoch}/{Config.EPOCHS}")
        logger.info(f"  Loss: {metrics['loss']:.4f}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1']:.4f}")
        
        # Log per-class metrics
        logger.info(f"  Per-class metrics:")
        for i, class_name in enumerate(self.class_names):
            logger.info(f"    {class_name}: "
                       f"P={metrics['per_class']['precision'][i]:.3f}, "
                       f"R={metrics['per_class']['recall'][i]:.3f}, "
                       f"F1={metrics['per_class']['f1'][i]:.3f}, "
                       f"Support={int(metrics['per_class']['support'][i])}")
        
        # Log confusion matrix
        logger.info(f"  Confusion Matrix:")
        cm = metrics['confusion_matrix']
        for i in range(len(cm)):
            logger.info(f"    {self.class_names[i]}: {cm[i]}")
        
        # TensorBoard logging
        if self.writer is not None:
            self.writer.add_scalar(f'{split}/loss', metrics['loss'], epoch)
            self.writer.add_scalar(f'{split}/accuracy', metrics['accuracy'], epoch)
            self.writer.add_scalar(f'{split}/precision', metrics['precision'], epoch)
            self.writer.add_scalar(f'{split}/recall', metrics['recall'], epoch)
            self.writer.add_scalar(f'{split}/f1', metrics['f1'], epoch)
            
            # Log per-class F1 scores
            for i, class_name in enumerate(self.class_names):
                self.writer.add_scalar(
                    f'{split}/f1_{class_name}',
                    metrics['per_class']['f1'][i],
                    epoch
                )
    
    def save_checkpoint(self, epoch, metrics, is_best=False, filename=None):
        """Save model checkpoint"""
        if filename is None:
            filename = f"checkpoint_epoch_{epoch}.pth"
        
        filepath = self.checkpoint_dir / filename
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'best_metric': self.best_metric,
            'metrics': metrics,
            'config': {
                'num_classes': self.num_classes,
                'class_names': self.class_names,
            }
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            shutil.copyfile(filepath, best_path)
            logger.info(f"Best model saved to {best_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_metric = checkpoint['best_metric']
        
        logger.info(f"Checkpoint loaded: epoch {self.current_epoch}, best metric {self.best_metric:.4f}")
    
    def train(self):
        """Main training loop"""
        logger.info("Starting training")
        logger.info(f"Training on device: {self.device}")
        
        # Load data
        logger.info("Loading cached features")
        train_loader = get_cached_dataloader(
            split='train',
            batch_size=Config.BATCH_SIZE,
            shuffle=True
        )
        val_loader = get_cached_dataloader(
            split='val',
            batch_size=Config.BATCH_SIZE,
            shuffle=False
        )
        
        logger.info(f"Training batches: {len(train_loader)}")
        logger.info(f"Validation batches: {len(val_loader)}")
        
        start_epoch = self.current_epoch + 1
        num_epochs = Config.DEBUG_NUM_EPOCHS if Config.DEBUG else Config.EPOCHS
        
        for epoch in range(start_epoch, num_epochs + 1):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            self.log_metrics(train_metrics, 'train', epoch)
            self.train_history.append(train_metrics)
            
            # Validate
            if epoch % Config.VAL_EVERY_N_EPOCHS == 0:
                val_metrics = self.validate(val_loader, epoch)
                self.log_metrics(val_metrics, 'val', epoch)
                self.val_history.append(val_metrics)
                
                # Update learning rate scheduler
                if self.scheduler is not None:
                    if Config.LR_SCHEDULER == 'plateau':
                        self.scheduler.step(val_metrics[Config.CHECKPOINT_METRIC])
                    else:
                        self.scheduler.step()
                
                # Log learning rate
                current_lr = self.optimizer.param_groups[0]['lr']
                logger.info(f"  Learning rate: {current_lr:.6f}")
                if self.writer:
                    self.writer.add_scalar('train/lr', current_lr, epoch)
                
                # Check if best model
                metric_value = val_metrics[Config.CHECKPOINT_METRIC]
                is_best = False
                
                if Config.CHECKPOINT_MODE == 'max':
                    if metric_value > self.best_metric:
                        self.best_metric = metric_value
                        is_best = True
                        logger.info(f"New best {Config.CHECKPOINT_METRIC}: {self.best_metric:.4f}")
                else:
                    if metric_value < self.best_metric:
                        self.best_metric = metric_value
                        is_best = True
                        logger.info(f"New best {Config.CHECKPOINT_METRIC}: {self.best_metric:.4f}")
                
                # Save checkpoint
                if Config.SAVE_BEST_ONLY:
                    if is_best:
                        self.save_checkpoint(epoch, val_metrics, is_best=True)
                else:
                    if epoch % Config.SAVE_CHECKPOINT_EVERY_N_EPOCHS == 0:
                        self.save_checkpoint(epoch, val_metrics)
                    if is_best:
                        self.save_checkpoint(epoch, val_metrics, is_best=True)
                
                # Early stopping check
                if self.early_stopping(metric_value):
                    logger.info(f"Early stopping triggered after {epoch} epochs")
                    break
            else:
                # Update scheduler even without validation
                if self.scheduler is not None and Config.LR_SCHEDULER != 'plateau':
                    self.scheduler.step()
        
        # Save training history
        self._save_training_history()
        
        # Close tensorboard writer
        if self.writer:
            self.writer.close()
        
        logger.info("Training completed")
        logger.info(f"Best {Config.CHECKPOINT_METRIC}: {self.best_metric:.4f}")
    
    def _save_training_history(self):
        """Save training history to JSON"""
        history = {
            'train': self.train_history,
            'val': self.val_history,
            'best_metric': self.best_metric,
            'config': {
                'epochs': Config.EPOCHS,
                'batch_size': Config.BATCH_SIZE,
                'learning_rate': Config.LEARNING_RATE,
                'num_classes': self.num_classes,
                'class_names': self.class_names,
            }
        }
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        history = convert_numpy(history)
        
        history_path = Config.RESULTS_DIR / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info(f"Training history saved to {history_path}")


def main():
    """Main entry point"""
    # Print configuration
    Config.print_config()
    
    # Check if cached features exist
    logger.info("Checking for cached features")
    extractor = FeatureExtractor()
    
    train_exists = extractor.check_cache_exists('train')
    val_exists = extractor.check_cache_exists('val')
    
    if not train_exists or not val_exists:
        logger.warning("Cached features not found")
        logger.info("Please run feature extraction first:")
        logger.info("  python preprocessing/extract_features.py --extract")
        logger.info("This will take 2-4 hours but is required for training")
        
        response = input("Do you want to extract features now? (y/n): ")
        if response.lower() == 'y':
            logger.info("Starting feature extraction")
            extract_all_features(force_recompute=False)
        else:
            logger.error("Cannot proceed without cached features. Exiting.")
            return
    else:
        logger.info("Cached features found for both train and val splits")
    
    # Initialize trainer
    trainer = Trainer()
    
    # Load checkpoint if specified
    if hasattr(Config, 'RESUME_CHECKPOINT') and Config.RESUME_CHECKPOINT:
        if Path(Config.RESUME_CHECKPOINT).exists():
            trainer.load_checkpoint(Config.RESUME_CHECKPOINT)
        else:
            logger.warning(f"Checkpoint not found: {Config.RESUME_CHECKPOINT}")
    
    # Start training
    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        # Save checkpoint
        trainer.save_checkpoint(
            trainer.current_epoch,
            {'interrupted': True},
            filename='interrupted_checkpoint.pth'
        )
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()