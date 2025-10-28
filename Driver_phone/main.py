"""
Main entry point for Driver Distraction Detection
Provides command-line interface for all operations:
- Feature extraction
- Model training
- Model evaluation
- Inference on new data
- Visualization of results
"""
import argparse
import logging
from pathlib import Path
import sys
import torch
import numpy as np

# Import project modules
from config import Config
from utils import (
    set_seed, 
    setup_logging,
    plot_confusion_matrix,
    plot_training_history,
    plot_per_class_metrics,
    analyze_dataset_statistics,
    predict_batch,
    save_classification_report,
    load_checkpoint
)
from preprocessing.extract_features import (
    extract_all_features,
    verify_cached_features,
    compute_feature_statistics,
    get_cached_dataloader,
    FeatureExtractor
)
from train import Trainer, CachedFeatureModel
from sklearn.metrics import confusion_matrix

# Setup logging
logger = logging.getLogger(__name__)


def extract_features_cmd(args):
    """
    Extract and cache features from raw images
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("Feature Extraction")
    logger.info("=" * 80)
    
    force_recompute = args.force
    
    if args.split == 'both':
        logger.info("Extracting features for both train and val splits")
        extract_all_features(force_recompute=force_recompute)
    else:
        logger.info(f"Extracting features for {args.split} split only")
        extractor = FeatureExtractor()
        extractor.extract_and_cache(split=args.split, batch_size=args.batch_size)
    
    # Verify extraction
    if args.verify:
        logger.info("\nVerifying cached features")
        verify_cached_features()
    
    # Compute statistics
    if args.stats:
        logger.info("\nComputing feature statistics")
        compute_feature_statistics()
    
    logger.info("Feature extraction completed successfully")


def train_model_cmd(args):
    """
    Train the model
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("Model Training")
    logger.info("=" * 80)
    
    # Set seed for reproducibility
    set_seed(Config.SEED)
    
    # Check if features are cached
    extractor = FeatureExtractor()
    train_exists = extractor.check_cache_exists('train')
    val_exists = extractor.check_cache_exists('val')
    
    if not train_exists or not val_exists:
        logger.error("Cached features not found")
        logger.error("Please run feature extraction first:")
        logger.error("  python main.py extract --split both")
        sys.exit(1)
    
    # Update config from args if provided
    if args.epochs:
        Config.EPOCHS = args.epochs
    if args.batch_size:
        Config.BATCH_SIZE = args.batch_size
    if args.lr:
        Config.LEARNING_RATE = args.lr
    
    # Print configuration
    Config.print_config()
    
    # Initialize trainer
    trainer = Trainer()
    
    # Load checkpoint if resuming
    if args.resume:
        checkpoint_path = Path(args.resume)
        if checkpoint_path.exists():
            trainer.load_checkpoint(checkpoint_path)
        else:
            logger.error(f"Checkpoint not found: {checkpoint_path}")
            sys.exit(1)
    
    # Start training
    try:
        trainer.train()
        logger.info("Training completed successfully")
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        trainer.save_checkpoint(
            trainer.current_epoch,
            {'interrupted': True},
            filename='interrupted_checkpoint.pth'
        )
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


def evaluate_model_cmd(args):
    """
    Evaluate trained model on validation set
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("Model Evaluation")
    logger.info("=" * 80)
    
    # Load model
    device = Config.DEVICE
    model = CachedFeatureModel(num_classes=Config.NUM_CLASSES).to(device)
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    checkpoint = load_checkpoint(model, checkpoint_path, device=device)
    logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Load validation data
    val_loader = get_cached_dataloader(
        split=args.split,
        batch_size=args.batch_size,
        shuffle=False
    )
    
    logger.info(f"Evaluating on {args.split} split with {len(val_loader)} batches")
    
    # Make predictions
    predictions, targets, probabilities = predict_batch(model, val_loader, device)
    
    # Compute metrics
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(targets, predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, average='weighted', zero_division=0
    )
    
    logger.info(f"\nOverall Metrics:")
    logger.info(f"  Accuracy:  {accuracy:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        targets, predictions, average=None, zero_division=0
    )
    
    logger.info(f"\nPer-Class Metrics:")
    for i, class_name in enumerate(Config.CLASS_NAMES):
        logger.info(f"  {class_name}:")
        logger.info(f"    Precision: {precision_per_class[i]:.4f}")
        logger.info(f"    Recall:    {recall_per_class[i]:.4f}")
        logger.info(f"    F1 Score:  {f1_per_class[i]:.4f}")
        logger.info(f"    Support:   {int(support_per_class[i])}")
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions)
    logger.info(f"\nConfusion Matrix:")
    for i in range(len(cm)):
        logger.info(f"  {Config.CLASS_NAMES[i]}: {cm[i]}")
    
    # Save results
    if args.save_results:
        results_dir = Config.RESULTS_DIR / 'evaluation'
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save classification report
        save_classification_report(
            targets, 
            predictions,
            Config.CLASS_NAMES,
            results_dir / 'classification_report.txt'
        )
        
        # Plot confusion matrix
        plot_confusion_matrix(
            cm,
            Config.CLASS_NAMES,
            save_path=results_dir / 'confusion_matrix.png',
            title=f'Confusion Matrix - {args.split.capitalize()} Set'
        )
        
        plot_confusion_matrix(
            cm,
            Config.CLASS_NAMES,
            save_path=results_dir / 'confusion_matrix_normalized.png',
            normalize=True,
            title=f'Normalized Confusion Matrix - {args.split.capitalize()} Set'
        )
        
        # Plot per-class metrics
        metrics_dict = {
            'per_class': {
                'precision': precision_per_class,
                'recall': recall_per_class,
                'f1': f1_per_class,
                'support': support_per_class
            }
        }
        
        plot_per_class_metrics(
            metrics_dict,
            Config.CLASS_NAMES,
            save_path=results_dir / 'per_class_metrics.png'
        )
        
        # Save predictions
        np.savez(
            results_dir / 'predictions.npz',
            predictions=predictions,
            targets=targets,
            probabilities=probabilities
        )
        
        logger.info(f"\nResults saved to {results_dir}")


def visualize_results_cmd(args):
    """
    Visualize training results and plots
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("Visualize Results")
    logger.info("=" * 80)
    
    import json
    
    # Load training history
    history_path = Config.RESULTS_DIR / 'training_history.json'
    
    if not history_path.exists():
        logger.error(f"Training history not found: {history_path}")
        logger.error("Please train the model first")
        sys.exit(1)
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    train_history = history['train']
    val_history = history['val']
    
    # Create visualizations directory
    vis_dir = Config.VISUALIZATIONS_DIR
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot training history
    logger.info("Plotting training history")
    plot_training_history(
        train_history,
        val_history,
        save_dir=vis_dir
    )
    
    logger.info(f"Visualizations saved to {vis_dir}")


def analyze_data_cmd(args):
    """
    Analyze dataset statistics
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("Dataset Analysis")
    logger.info("=" * 80)
    
    # Check if features are cached
    extractor = FeatureExtractor()
    if not extractor.check_cache_exists(args.split):
        logger.error(f"Cached features not found for {args.split} split")
        logger.error("Please run feature extraction first")
        sys.exit(1)
    
    # Load data
    dataloader = get_cached_dataloader(
        split=args.split,
        batch_size=32,
        shuffle=False
    )
    
    # Analyze statistics
    analysis_dir = Config.RESULTS_DIR / 'analysis'
    analysis_dir.mkdir(parents=True, exist_ok=True)
    
    stats = analyze_dataset_statistics(
        dataloader,
        Config.CLASS_NAMES,
        save_dir=analysis_dir
    )
    
    logger.info(f"\nAnalysis results saved to {analysis_dir}")


def inference_cmd(args):
    """
    Run inference on new sequences
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 80)
    logger.info("Inference")
    logger.info("=" * 80)
    
    # Load model
    device = Config.DEVICE
    model = CachedFeatureModel(num_classes=Config.NUM_CLASSES).to(device)
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    checkpoint = load_checkpoint(model, checkpoint_path, device=device)
    logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    model.eval()
    
    # Check input type
    input_path = Path(args.input)
    
    if input_path.is_dir():
        logger.info(f"Running inference on directory: {input_path}")
        # TODO: Implement directory inference
        logger.error("Directory inference not yet implemented")
        sys.exit(1)
    else:
        logger.info(f"Running inference on single file: {input_path}")
        # TODO: Implement single file inference
        logger.error("Single file inference not yet implemented")
        sys.exit(1)
    
    logger.info("Inference completed")


def main():
    """Main entry point with argument parsing"""
    
    # Setup base logging
    setup_logging(Config.LOGS_DIR)
    
    parser = argparse.ArgumentParser(
        description='Driver Distraction Detection - Multi-modal deep learning system',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract features from raw images
  python main.py extract --split both
  
  # Train model
  python main.py train --epochs 100 --batch-size 8
  
  # Resume training from checkpoint
  python main.py train --resume checkpoints/interrupted_checkpoint.pth
  
  # Evaluate model
  python main.py evaluate --checkpoint checkpoints/best_model.pth --split val
  
  # Visualize training results
  python main.py visualize
  
  # Analyze dataset
  python main.py analyze --split train
  
  # Run inference
  python main.py inference --checkpoint checkpoints/best_model.pth --input data/test/sequence.mp4
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Extract features command
    extract_parser = subparsers.add_parser('extract', help='Extract and cache features')
    extract_parser.add_argument('--split', type=str, default='both', 
                               choices=['train', 'val', 'both'],
                               help='Dataset split to process')
    extract_parser.add_argument('--batch-size', type=int, default=4,
                               help='Batch size for feature extraction')
    extract_parser.add_argument('--force', action='store_true',
                               help='Force recompute even if cache exists')
    extract_parser.add_argument('--verify', action='store_true',
                               help='Verify cached features after extraction')
    extract_parser.add_argument('--stats', action='store_true',
                               help='Compute feature statistics')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--epochs', type=int, default=None,
                             help='Number of epochs (overrides config)')
    train_parser.add_argument('--batch-size', type=int, default=None,
                             help='Batch size (overrides config)')
    train_parser.add_argument('--lr', type=float, default=None,
                             help='Learning rate (overrides config)')
    train_parser.add_argument('--resume', type=str, default=None,
                             help='Path to checkpoint to resume from')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate trained model')
    eval_parser.add_argument('--checkpoint', type=str, required=True,
                            help='Path to model checkpoint')
    eval_parser.add_argument('--split', type=str, default='val',
                            choices=['train', 'val'],
                            help='Dataset split to evaluate on')
    eval_parser.add_argument('--batch-size', type=int, default=16,
                            help='Batch size for evaluation')
    eval_parser.add_argument('--save-results', action='store_true', default=True,
                            help='Save evaluation results and plots')
    
    # Visualize command
    vis_parser = subparsers.add_parser('visualize', help='Visualize training results')
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze dataset statistics')
    analyze_parser.add_argument('--split', type=str, default='train',
                               choices=['train', 'val'],
                               help='Dataset split to analyze')
    
    # Inference command
    inference_parser = subparsers.add_parser('inference', help='Run inference on new data')
    inference_parser.add_argument('--checkpoint', type=str, required=True,
                                 help='Path to model checkpoint')
    inference_parser.add_argument('--input', type=str, required=True,
                                 help='Input file or directory')
    inference_parser.add_argument('--output', type=str, default=None,
                                 help='Output directory for results')
    inference_parser.add_argument('--visualize', action='store_true',
                                 help='Visualize predictions')
    
    args = parser.parse_args()
    
    # Execute command
    if args.command == 'extract':
        extract_features_cmd(args)
    elif args.command == 'train':
        train_model_cmd(args)
    elif args.command == 'evaluate':
        evaluate_model_cmd(args)
    elif args.command == 'visualize':
        visualize_results_cmd(args)
    elif args.command == 'analyze':
        analyze_data_cmd(args)
    elif args.command == 'inference':
        inference_cmd(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()