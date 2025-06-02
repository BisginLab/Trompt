# train_dual_vocabulary_sec_.py
"""Training script for Trompt model with BOTH vocabulary approaches."""
import argparse
import os
import os.path as osp
import psutil
import gc
import csv
import sys
from datetime import datetime
from collections import defaultdict
import numpy as np
import logging
import pandas as pd
import torch
import torch.serialization
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import torch_frame
from torch_frame.data import DataLoader
from torch_frame.datasets import AndroidSecurity
from torch_frame.nn import Trompt
from torch_frame.data import Dataset
from sklearn.metrics import roc_auc_score, accuracy_score
from torch_frame.data.stats import StatType  # or adjust import as needed
from dataclasses import dataclass
from typing import Optional

@dataclass
class StandardConfig:
    """Standardized hyperparameters for fair comparison across all dataset sizes."""
    # Model architecture
    channels: int = 72
    num_prompts: int = 72
    num_layers: int = 8
    dropout: float = 0.5
    
    # Training params
    batch_size: int = 32
    lr: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-3
    epochs: int = 100
    patience: int = 20
    scheduler_t0: int = 12
    warmup_epochs: int = 10
    
    # Optimization
    max_grad_norm: float = 0.5
    label_smoothing: float = 0.2
    gradient_accumulation_steps: int = 4
    mixup_alpha: float = 0.3

class DatasetWithCustomStats(Dataset):
    """Dataset that allows setting custom col_stats."""
    def __init__(self, df, col_to_stype, target_col, custom_col_stats=None):
        super().__init__(df, col_to_stype, target_col)
        if custom_col_stats is not None:
            self._custom_col_stats = custom_col_stats
    
    @property 
    def col_stats(self):
        if hasattr(self, '_custom_col_stats'):
            return self._custom_col_stats
        return super().col_stats

# Define features based on MI ranking
SELECTED_FEATURES = [
    'ContentRating', 'Genre', 'CurrentVersion', 'AndroidVersion', 
    'DeveloperCategory', 'lowest_android_version', 'highest_android_version',
    'privacy_policy_link', 'developer_website', 'days_since_last_update',
    'isSpamming', 'max_downloads_log', 'LenWhatsNew', 'PHONE',
    'OneStarRatings', 'developer_address', 'FourStarRatings', 'intent',
    'ReviewsAverage', 'STORAGE', 'LastUpdated', 'TwoStarRatings',
    'LOCATION', 'FiveStarRatings', 'ThreeStarRatings'
]

def create_datasets_with_vocabulary_approach(args, approach='realistic'):
    """
    Create datasets with either 'realistic' or 'consistent' vocabulary approach.
    
    Args:
        approach: 'realistic' = use only categories seen in training split
                 'consistent' = use full dataset vocabulary for all models
    """
    print(f"\n=== Creating datasets with {approach.upper()} vocabulary approach ===")
    
    # Load indices for the specified dataset size
    if args.dataset_size == '10k':
        train_indices = np.load(os.path.join(args.indices_dir, 'train_indices_10000.npy'))
        val_indices = np.load(os.path.join(args.indices_dir, 'val_indices_10000.npy'))
        test_indices = np.load(os.path.join(args.indices_dir, 'test_indices_10000.npy'))
    elif args.dataset_size == '100k':
        train_indices = np.load(os.path.join(args.indices_dir, 'train_indices_100000.npy'))
        val_indices = np.load(os.path.join(args.indices_dir, 'val_indices_100000.npy'))
        test_indices = np.load(os.path.join(args.indices_dir, 'test_indices_100000.npy'))
    else:  # full dataset
        # Use AndroidSecurity's built-in splits
        full_dataset = AndroidSecurity(root=args.data_dir)
        with torch.device('cpu'):
            full_dataset.materialize()
        
        train_dataset = full_dataset[full_dataset.train_indices]
        val_dataset = full_dataset[full_dataset.val_indices]
        test_dataset = full_dataset[full_dataset.test_indices]
        
        return train_dataset, val_dataset, test_dataset, full_dataset.col_stats, full_dataset.col_names_dict
    
    # Load and preprocess data
    csv_path = os.path.join(args.data_dir, 'corrected_permacts.csv')
    df = pd.read_csv(csv_path, usecols=SELECTED_FEATURES + ['status'])
    df.index = np.arange(len(df))
    
    # Create splits
    train_df = df.loc[train_indices].copy().dropna()
    val_df = df.loc[val_indices].copy().dropna()
    test_df = df.loc[test_indices].copy().dropna()
    
    print(f"Split sizes after dropping NaNs:")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Get column type mappings
    full_dataset = AndroidSecurity(root=args.data_dir)
    col_to_stype = full_dataset.col_to_stype
    
    if approach == 'realistic':
        # REALISTIC APPROACH: Use only categories seen in training split
        print("Using REALISTIC vocabulary (training split only)")
        
        train_dataset = Dataset(train_df, col_to_stype, target_col='status')
        val_dataset = Dataset(val_df, col_to_stype, target_col='status')
        test_dataset = Dataset(test_df, col_to_stype, target_col='status')
        
        # Materialize datasets (this computes col_stats from each split)
        train_dataset.materialize()
        val_dataset.materialize()
        test_dataset.materialize()
        
        # Use training dataset's vocabularies for all
        col_stats = train_dataset.col_stats
        col_names_dict = train_dataset.convert_to_tensor_frame.col_names_dict
        
        print("DEBUG: col_stats for ContentRating:", col_stats.get('ContentRating', {}))
        print("DEBUG: col_stats for Genre:", col_stats.get('Genre', {}))
        
        for col_name, stats in col_stats.items():
            if train_dataset.col_to_stype[col_name] == torch_frame.categorical:
                if StatType.COUNT in stats:
                    n_cats = len(stats[StatType.COUNT][0])
                else:
                    n_cats = 0
                print(f"DEBUG: {col_name} categories: {n_cats}")
        
    else:  # approach == 'consistent'
        # CONSISTENT APPROACH: Use full dataset vocabulary for all models
        print("Using CONSISTENT vocabulary (full dataset)")
        
        # First materialize full dataset to get complete vocabularies
        with torch.device('cpu'):
            full_dataset.materialize()
        
        # Get complete vocabularies from full dataset
        full_col_stats = full_dataset.col_stats.copy()
        full_col_names_dict = full_dataset.col_names_dict.copy()
        
        # Create datasets with custom col_stats
        train_dataset = DatasetWithCustomStats(train_df, col_to_stype, target_col='status', custom_col_stats=full_col_stats)
        val_dataset = DatasetWithCustomStats(val_df, col_to_stype, target_col='status', custom_col_stats=full_col_stats)
        test_dataset = DatasetWithCustomStats(test_df, col_to_stype, target_col='status', custom_col_stats=full_col_stats)
        
        # Now materialize with the full vocabularies
        train_dataset.materialize()
        val_dataset.materialize()
        test_dataset.materialize()
        
        col_stats = full_col_stats
        col_names_dict = full_col_names_dict
        
        print("DEBUG: col_stats for ContentRating:", col_stats.get('ContentRating', {}))
        print("DEBUG: col_stats for Genre:", col_stats.get('Genre', {}))
        
        for col_name, stats in col_stats.items():
            if train_dataset.col_to_stype[col_name] == torch_frame.categorical:
                if StatType.COUNT in stats:
                    n_cats = len(stats[StatType.COUNT][0])
                else:
                    n_cats = 0
                print(f"DEBUG: {col_name} categories: {n_cats}")
    
    # Print vocabulary comparison
    print(f"\nVocabulary sizes for {approach} approach:")
    for col_name, stats in col_stats.items():
        if col_to_stype[col_name] == torch_frame.categorical:
            if StatType.COUNT in stats:
                n_cats = len(stats[StatType.COUNT][0])
            else:
                n_cats = 0
            print(f"  {col_name}: {n_cats} categories")
    
    return train_dataset, val_dataset, test_dataset, col_stats, col_names_dict

def train_and_evaluate_approach(args, approach):
    """Train and evaluate a model with the specified vocabulary approach."""
    
    print(f"\n{'='*80}")
    print(f"TRAINING WITH {approach.upper()} VOCABULARY APPROACH")
    print(f"{'='*80}")
    
    # Create datasets with the specified approach
    train_dataset, val_dataset, test_dataset, col_stats, col_names_dict = \
        create_datasets_with_vocabulary_approach(args, approach)
    
    # Create model-specific log directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = osp.join(args.checkpoint_dir, f'run_{timestamp}_{args.dataset_size}_{approach}')
    os.makedirs(log_dir, exist_ok=True)
    
    # Setup logging for this approach
    log_file = osp.join(log_dir, 'training.log')
    csv_file = osp.join(log_dir, 'metrics.csv')
    csv_logger = csv.writer(open(csv_file, 'w'))
    csv_logger.writerow(['epoch', 'learning_rate', 'train_loss', 'train_acc', 'val_acc', 'test_acc'])
    
    # Save configuration
    config = vars(args).copy()
    config['vocabulary_approach'] = approach
    config['total_categories'] = sum(
        len(stats.get('COUNT', ([], []))[0])
        for col_name, stats in col_stats.items()
        if train_dataset.col_to_stype[col_name] == torch_frame.categorical
    )
    
    with open(osp.join(log_dir, 'config.txt'), 'w') as f:
        for key, value in config.items():
            f.write(f'{key}: {value}\n')
    
    # Create data loaders
    loader_kwargs = {
        'batch_size': args.batch_size,
        'pin_memory': True,
        'num_workers': 0,
        'persistent_workers': False,
    }
    
    train_loader = DataLoader(train_dataset.tensor_frame, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset.tensor_frame, **loader_kwargs)
    test_loader = DataLoader(test_dataset.tensor_frame, **loader_kwargs)
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Trompt(
        channels=args.channels,
        num_prompts=args.num_prompts,
        num_layers=args.num_layers,
        out_channels=2,
        col_stats=col_stats,
        col_names_dict=col_names_dict
    ).to(device)
    
    # Training setup
    scaler = torch.cuda.amp.GradScaler()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=args.scheduler_t0, T_mult=2, eta_min=args.min_lr)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # Training loop
    best_val_acc = 0
    best_test_acc = 0
    patience_counter = 0
    best_epoch = 0
    
    best_model_path = osp.join(log_dir, f'best_model_{args.dataset_size}_{approach}.pt')
    
    print(f"\nStarting training for {approach} approach...")
    
    for epoch in range(1, args.epochs + 1):
        # Training
        model.train()
        total_loss = 0
        optimizer.zero_grad(set_to_none=True)
        
        for i, tf in enumerate(tqdm(train_loader, desc=f"Epoch {epoch:3d}")):
            tf = tf.to(device, non_blocking=True)
            
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                out = model(tf)
                loss = F.cross_entropy(
                    out.view(-1, 2),
                    tf.y.repeat_interleave(model.num_layers)
                ) / args.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (i + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            
            total_loss += loss.item() * args.gradient_accumulation_steps
            
            if i % 10 == 0:
                torch.cuda.empty_cache()
                gc.collect()
        
        scheduler.step()
        train_loss = total_loss / len(train_loader)
        train_acc = evaluate_model(model, train_loader, device, "Train")
        
        # Validation
        val_acc = evaluate_model(model, val_loader, device, "Val")
        test_acc = best_test_acc  # Use previous best test acc unless we improve
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            test_acc = evaluate_model(model, test_loader, device, "Test")
            best_test_acc = test_acc
            best_epoch = epoch
            patience_counter = 0
            
            # FIXED: Save col_stats and col_names_dict in checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': best_val_acc,
                'test_acc': best_test_acc,
                'config': config,
                'vocabulary_approach': approach,
                'col_stats': col_stats,  # ADDED THIS
                'col_names_dict': col_names_dict,  # ADDED THIS
            }, best_model_path)
        else:
            patience_counter += 1
        
        # Log metrics
        csv_logger.writerow([epoch, scheduler.get_last_lr()[0], train_loss, train_acc, val_acc, test_acc])
        
        print(f"Epoch {epoch:3d} - "
              f"LR: {scheduler.get_last_lr()[0]:.2e}, "
              f"Train Loss: {train_loss:.4f}, "
              f"Train Acc: {train_acc:.4f}, "
              f"Val Acc: {val_acc:.4f}, "
              f"Best Test: {best_test_acc:.4f}")
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping! No improvement for {args.patience} epochs.")
            break
        
        gc.collect()
        torch.cuda.empty_cache()
    
    # Final results
    results = {
        'approach': approach,
        'dataset_size': args.dataset_size,
        'best_val_acc': best_val_acc,
        'best_test_acc': best_test_acc,
        'best_epoch': best_epoch,
        'total_categories': config['total_categories'],
        'model_path': best_model_path,
        'log_dir': log_dir
    }
    
    print(f"\n{approach.upper()} APPROACH RESULTS:")
    print(f"Best Val Acc: {best_val_acc:.4f}")
    print(f"Best Test Acc: {best_test_acc:.4f}")
    print(f"Total Categories: {config['total_categories']}")
    print(f"Model saved to: {best_model_path}")
    
    return results

@torch.no_grad()
def evaluate_model(model, loader, device, desc="Eval"):
    """Evaluate model and return accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    gc.collect()
    torch.cuda.empty_cache()
    
    for tf in tqdm(loader, desc=desc):
        tf = tf.to(device, non_blocking=True)
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            pred = model(tf).mean(dim=1).argmax(dim=-1)
            correct += (tf.y == pred).sum().item()
            total += len(tf.y)
    
    return correct / total

def compare_vocabulary_approaches(results_realistic, results_consistent):
    """Compare and analyze the two vocabulary approaches."""
    
    print(f"\n{'='*80}")
    print("VOCABULARY APPROACH COMPARISON")
    print(f"{'='*80}")
    
    print(f"\nDataset Size: {results_realistic['dataset_size']}")
    print(f"{'Metric':<20} {'Realistic':<12} {'Consistent':<12} {'Difference':<12}")
    print("-" * 60)
    
    val_diff = results_consistent['best_val_acc'] - results_realistic['best_val_acc']
    test_diff = results_consistent['best_test_acc'] - results_realistic['best_test_acc']
    cat_diff = results_consistent['total_categories'] - results_realistic['total_categories']
    
    print(f"{'Val Accuracy':<20} {results_realistic['best_val_acc']:<12.4f} {results_consistent['best_val_acc']:<12.4f} {val_diff:<12.4f}")
    print(f"{'Test Accuracy':<20} {results_realistic['best_test_acc']:<12.4f} {results_consistent['best_test_acc']:<12.4f} {test_diff:<12.4f}")
    print(f"{'Total Categories':<20} {results_realistic['total_categories']:<12} {results_consistent['total_categories']:<12} {cat_diff:<12}")
    
    print(f"\nAnalysis:")
    if test_diff > 0.005:  # 0.5% improvement threshold
        print(f"✅ CONSISTENT vocabulary gives {test_diff:.1%} better test performance")
        print("   → Model benefits from seeing full categorical space during training")
    elif test_diff < -0.005:
        print(f"⚠️  REALISTIC vocabulary gives {-test_diff:.1%} better test performance")
        print("   → Model may be overfitting to unused categories in consistent approach")
    else:
        print(f"➡️  Similar performance ({test_diff:.1%} difference)")
        print("   → Vocabulary coverage has minimal impact for this dataset size")
    
    print(f"\nVocabulary Coverage Impact:")
    if results_consistent['total_categories'] == 0:
        coverage_ratio = 0
    else:
        coverage_ratio = results_realistic['total_categories'] / results_consistent['total_categories']
    print(f"Realistic approach uses {coverage_ratio:.1%} of full vocabulary")
    if coverage_ratio < 0.5:
        print("⚠️  Significant vocabulary reduction - realistic approach may miss important categories")
    else:
        print("✅ Good vocabulary coverage in realistic approach")
    
    # Save comparison results
    comparison = {
        'dataset_size': results_realistic['dataset_size'],
        'realistic_val_acc': results_realistic['best_val_acc'],
        'realistic_test_acc': results_realistic['best_test_acc'],
        'realistic_categories': results_realistic['total_categories'],
        'consistent_val_acc': results_consistent['best_val_acc'],
        'consistent_test_acc': results_consistent['best_test_acc'],
        'consistent_categories': results_consistent['total_categories'],
        'val_difference': val_diff,
        'test_difference': test_diff,
        'vocabulary_coverage_ratio': coverage_ratio
    }
    
    return comparison

def get_standardized_hyperparameters(args):
    """Apply standardized hyperparameters for fair comparison."""
    config = StandardConfig()
    
    # Only override if not explicitly set by command line
    for param, value in vars(config).items():
        if hasattr(args, param) and getattr(args, param) is None:
            setattr(args, param, value)
    
    print("\n🔧 Using standardized hyperparameters for fair comparison:")
    print(f"Model Architecture:")
    print(f"  Channels: {args.channels}")
    print(f"  Prompts: {args.num_prompts}")
    print(f"  Layers: {args.num_layers}")
    print(f"  Dropout: {args.dropout}")
    print(f"\nTraining Parameters:")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Weight Decay: {args.weight_decay}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Scheduler T0: {args.scheduler_t0}")
    print(f"  Label Smoothing: {args.label_smoothing}")
    print("  (Same across all dataset sizes)\n")
    
    return args

def main():
    parser = argparse.ArgumentParser(description='Train Trompt with dual vocabulary approaches')
    parser.add_argument('--data_dir', type=str, default='data/android_security')
    parser.add_argument('--indices_dir', type=str, default='indices')
    parser.add_argument('--dataset_size', type=str, choices=['10k', '100k', 'full'], required=True)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    
    # Model hyperparameters (scale with dataset size)
    parser.add_argument('--channels', type=int, default=None)
    parser.add_argument('--num_prompts', type=int, default=None)
    parser.add_argument('--num_layers', type=int, default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    
    # Training hyperparameters
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--min_lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--scheduler_t0', type=int, default=None)
    parser.add_argument('--warmup_epochs', type=int, default=None)
    parser.add_argument('--label_smoothing', type=float, default=None)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=None)
    parser.add_argument('--mixup_alpha', type=float, default=None)
    
    # Other arguments
    parser.add_argument('--max_grad_norm', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    
    # Vocabulary approach selection
    parser.add_argument('--approaches', nargs='+', choices=['realistic', 'consistent', 'both'], 
                       default=['both'], help='Which vocabulary approaches to use')
    
    args = parser.parse_args()
    
    # Apply standardized hyperparameters
    args = get_standardized_hyperparameters(args)
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    
    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    print(f"Training {args.dataset_size} model with approaches: {args.approaches}")
    
    # Run experiments based on requested approaches
    results = {}
    
    if 'both' in args.approaches or 'realistic' in args.approaches:
        results['realistic'] = train_and_evaluate_approach(args, 'realistic')
    
    if 'both' in args.approaches or 'consistent' in args.approaches:
        results['consistent'] = train_and_evaluate_approach(args, 'consistent')
    
    # Compare approaches if both were run
    if 'realistic' in results and 'consistent' in results:
        comparison = compare_vocabulary_approaches(results['realistic'], results['consistent'])
        
        # Save comparison to file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        comparison_file = osp.join(args.checkpoint_dir, f'vocabulary_comparison_{args.dataset_size}_{timestamp}.txt')
        
        with open(comparison_file, 'w') as f:
            f.write("VOCABULARY APPROACH COMPARISON\n")
            f.write("=" * 80 + "\n\n")
            
            for key, value in comparison.items():
                f.write(f"{key}: {value}\n")
        
        print(f"\nComparison saved to: {comparison_file}")
    
    print(f"\nAll experiments completed for {args.dataset_size} dataset!")

if __name__ == '__main__':
    main()