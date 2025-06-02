# eval_with_args.py
#!/usr/bin/env python3
"""Plotting script that ACTUALLY works with saved vocabularies."""

import sys
import os
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
from sklearn.metrics import roc_curve, auc, accuracy_score, roc_auc_score, precision_recall_curve
from tqdm import tqdm
import torch.nn.functional as F
import torch_frame
from torch_frame.data.stats import StatType

sys.path.append('/home/umflint.edu/koernerg/frame/pytorch-frame')

from torch_frame.datasets import AndroidSecurity
from torch_frame import stype
from torch_frame.data import Dataset
from torch_frame.nn import Trompt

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

# EXACT same features as training script
SELECTED_FEATURES = [
    'ContentRating', 'Genre', 'CurrentVersion', 'AndroidVersion', 
    'DeveloperCategory', 'lowest_android_version', 'highest_android_version',
    'privacy_policy_link', 'developer_website', 'days_since_last_update',
    'isSpamming', 'max_downloads_log', 'LenWhatsNew', 'PHONE',
    'OneStarRatings', 'developer_address', 'FourStarRatings', 'intent',
    'ReviewsAverage', 'STORAGE', 'LastUpdated', 'TwoStarRatings',
    'LOCATION', 'FiveStarRatings', 'ThreeStarRatings'
]

def create_evaluation_datasets(dataset_size, approach, col_stats, col_names_dict):
    """Create datasets for evaluation using saved vocabulary."""
    
    print(f"Creating evaluation datasets: {dataset_size} {approach}")
    
    if dataset_size == 'full':
        # Use AndroidSecurity's built-in splits
        full_dataset = AndroidSecurity(root='data/android_security')
        with torch.device('cpu'):
            full_dataset.materialize()
        
        val_dataset = full_dataset[full_dataset.val_indices]
        test_dataset = full_dataset[full_dataset.test_indices]
        
        return val_dataset, test_dataset
    
    # Load indices for the specified dataset size
    if dataset_size == '10k':
        val_indices = np.load('indices/val_indices_10000.npy')
        test_indices = np.load('indices/test_indices_10000.npy')
    elif dataset_size == '100k':
        val_indices = np.load('indices/val_indices_100000.npy')
        test_indices = np.load('indices/test_indices_100000.npy')
    
    # Load and preprocess data
    csv_path = 'data/android_security/corrected_permacts.csv'
    df = pd.read_csv(csv_path, usecols=SELECTED_FEATURES + ['status'])
    df.index = np.arange(len(df))
    
    # Create splits
    val_df = df.loc[val_indices].copy().dropna()
    test_df = df.loc[test_indices].copy().dropna()
    
    # Get column type mappings
    full_dataset = AndroidSecurity(root='data/android_security')
    col_to_stype = full_dataset.col_to_stype
    
    # Create datasets with the EXACT same col_stats from training
    val_dataset = DatasetWithCustomStats(val_df, col_to_stype, target_col='status', custom_col_stats=col_stats)
    test_dataset = DatasetWithCustomStats(test_df, col_to_stype, target_col='status', custom_col_stats=col_stats)
    
    # Materialize with the saved vocabularies
    val_dataset.materialize()
    test_dataset.materialize()
    
    return val_dataset, test_dataset

def evaluate_model_on_dataset(model, dataset, device, batch_size=1024):
    """Evaluate model and return metrics."""
    
    model.eval()
    tensor_frame = dataset.tensor_frame
    
    # Get total number of samples
    total_samples = tensor_frame.y.size(0)
    all_probs = []
    
    with torch.no_grad():
        # Process in batches to avoid OOM
        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)
            
            # Create batch tensor frame
            batch_tensor_frame = tensor_frame[start_idx:end_idx]
            
            # Forward pass
            out = model(batch_tensor_frame.to(device))
            # Average predictions across layers and get probabilities
            batch_probs = F.softmax(out.mean(dim=1), dim=1)[:, 1].cpu().numpy()
            all_probs.append(batch_probs)
    
    # Concatenate all probabilities
    probs = np.concatenate(all_probs)
    preds = (probs > 0.5).astype(int)
    
    y_true = tensor_frame.y.numpy()
    
    accuracy = accuracy_score(y_true, preds)
    roc_auc = roc_auc_score(y_true, probs)
    
    fpr, tpr, _ = roc_curve(y_true, probs)
    precision, recall, _ = precision_recall_curve(y_true, probs)
    pr_auc = auc(recall, precision)
    
    return {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'fpr': fpr,
        'tpr': tpr,
        'precision': precision,
        'recall': recall
    }

def load_and_evaluate_model(checkpoint_path, model_name):
    """Load model from checkpoint and evaluate it."""
    
    print(f"\nEvaluating {model_name}")
    print("-" * 50)
    
    try:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # Handle both old and new checkpoint formats
        if 'vocab_info' in checkpoint:
            print("Found vocabulary info in checkpoint")
            col_stats = checkpoint['vocab_info']['col_stats']
            col_names_dict = checkpoint['vocab_info']['col_names_dict']
            config = checkpoint['args']  # New format uses 'args' instead of 'config'
        elif 'col_stats' in checkpoint and 'col_names_dict' in checkpoint:
            print("Found legacy vocabulary format")
            col_stats = checkpoint['col_stats']
            col_names_dict = checkpoint['col_names_dict']
            config = checkpoint['config']
        else:
            print(f"ERROR: {model_name} checkpoint missing vocabulary data!")
            return None
        
        # Get column type mappings from AndroidSecurity dataset
        full_dataset = AndroidSecurity(root='data/android_security')
        col_to_stype = full_dataset.col_to_stype
        
        # Debug print vocabulary sizes
        print("\nVocabulary sizes:")
        for col_name, stats in col_stats.items():
            if col_to_stype[col_name] == torch_frame.stype.categorical:
                if StatType.COUNT in stats:
                    n_cats = len(stats[StatType.COUNT][0])
                    print(f"- {col_name}: {n_cats} categories")
        
        print(f"Loaded checkpoint: epoch {checkpoint['epoch']}")
        print(f"Val accuracy: {checkpoint['val_acc']:.4f}")
        print(f"Test accuracy: {checkpoint['test_acc']:.4f}")
        
        # Extract dataset size and approach
        size = model_name.split('_')[0]  # '10k', '100k', 'full'
        approach = model_name.split('_')[1]  # 'realistic', 'consistent'
        
        # Create evaluation datasets using saved vocabularies
        val_dataset, test_dataset = create_evaluation_datasets(size, approach, col_stats, col_names_dict)
        
        # Create model with exact same architecture
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Trompt(
            channels=config['channels'],
            out_channels=2,
            num_prompts=config['num_prompts'],
            num_layers=config['num_layers'],
            col_stats=col_stats,
            col_names_dict=col_names_dict,
        ).to(device)
        
        # Load model weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Model architecture matches checkpoint!")
        
        # Evaluate on validation and test sets
        print("Evaluating validation set...")
        val_results = evaluate_model_on_dataset(model, val_dataset, device)
        
        print("Evaluating test set...")
        test_results = evaluate_model_on_dataset(model, test_dataset, device)
        
        print(f"Results:")
        print(f"  Val - Acc: {val_results['accuracy']:.4f}, ROC-AUC: {val_results['roc_auc']:.4f}")
        print(f"  Test - Acc: {test_results['accuracy']:.4f}, ROC-AUC: {test_results['roc_auc']:.4f}")
        
        return {
            'model_name': model_name,
            'size': size,
            'approach': approach,
            'val': val_results,
            'test': test_results,
            'checkpoint_val_acc': checkpoint['val_acc'],
            'checkpoint_test_acc': checkpoint['test_acc']
        }
        
    except Exception as e:
        print(f"ERROR evaluating {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_plots(all_results, dataset_size=None):
    """Create the ROC curve plots."""
    
    print(f"\nCreating ROC curve plots...")
    
    # Filter out failed evaluations
    valid_results = {k: v for k, v in all_results.items() if v is not None}
    
    if not valid_results:
        print("No valid results to plot!")
        return
    
    # Set up colors and styles
    colors = {'10k': 'blue', '100k': 'green', 'full': 'red'}
    styles = {'realistic': '-', 'consistent': '--'}
    
    if dataset_size == 'all':
        # Create separate plots for each approach
        create_approach_plots(valid_results, colors)
        print(f"Plots saved as: trompt_roc_curves_realistic.png and trompt_roc_curves_consistent.png")
    else:
        # Original single plot
        create_single_plot(valid_results, colors, styles, dataset_size)

def create_approach_plots(valid_results, colors):
    """Create separate plots for realistic and consistent approaches."""
    
    approaches = ['realistic', 'consistent']
    
    for approach in approaches:
        # Filter results for this approach
        approach_results = {k: v for k, v in valid_results.items() if v['approach'] == approach}
        
        if not approach_results:
            print(f"No results found for {approach} approach")
            continue
            
        # Create plot for this approach
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        title_suffix = f" - {approach.capitalize()} Approach"
        
        # ROC - Validation Set
        ax1.set_title(f'ROC Curves - Validation Set{title_suffix}', fontsize=14, fontweight='bold')
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        
        for model_name, results in approach_results.items():
            size = results['size']
            
            fpr = results['val']['fpr']
            tpr = results['val']['tpr']
            roc_auc = results['val']['roc_auc']
            
            label = f'{size} (AUC={roc_auc:.3f})'
            ax1.plot(fpr, tpr, color=colors[size], linewidth=2, label=label)
        
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # ROC - Test Set
        ax2.set_title(f'ROC Curves - Test Set{title_suffix}', fontsize=14, fontweight='bold')
        ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
        
        for model_name, results in approach_results.items():
            size = results['size']
            
            fpr = results['test']['fpr']
            tpr = results['test']['tpr']
            roc_auc = results['test']['roc_auc']
            
            label = f'{size} (AUC={roc_auc:.3f})'
            ax2.plot(fpr, tpr, color=colors[size], linewidth=2, label=label)
        
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_file = f"trompt_roc_curves_{approach}.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Plot saved as: {output_file}")

def create_single_plot(valid_results, colors, styles, dataset_size):
    """Create the original single plot with all models."""
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Set title based on dataset size
    if dataset_size:
        title_suffix = f" - {dataset_size.upper()} Dataset"
    else:
        title_suffix = ""
    
    # ROC - Validation Set
    ax1.set_title(f'ROC Curves - Validation Set{title_suffix}', fontsize=14, fontweight='bold')
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    
    for model_name, results in valid_results.items():
        size = results['size']
        approach = results['approach']
        
        fpr = results['val']['fpr']
        tpr = results['val']['tpr']
        roc_auc = results['val']['roc_auc']
        
        label = f'{size}_{approach} (AUC={roc_auc:.3f})'
        ax1.plot(fpr, tpr, color=colors[size], linestyle=styles[approach], 
                label=label, linewidth=2)
    
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # ROC - Test Set
    ax2.set_title(f'ROC Curves - Test Set{title_suffix}', fontsize=14, fontweight='bold')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    
    for model_name, results in valid_results.items():
        size = results['size']
        approach = results['approach']
        
        fpr = results['test']['fpr']
        tpr = results['test']['tpr']
        roc_auc = results['test']['roc_auc']
        
        label = f'{size}_{approach} (AUC={roc_auc:.3f})'
        ax2.plot(fpr, tpr, color=colors[size], linestyle=styles[approach],
                label=label, linewidth=2)
    
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Set output filename based on dataset size
    if dataset_size:
        output_file = f"trompt_roc_curves_{dataset_size}.png"
    else:
        output_file = "trompt_roc_curves.png"
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Plot saved as: {output_file}")
    
    # Summary table
    print(f"\nSUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Model':<15} {'Split':<5} {'Accuracy':<8} {'ROC-AUC':<8} {'PR-AUC':<8}")
    print(f"{'='*80}")
    
    for model_name, results in valid_results.items():
        for split in ['val', 'test']:
            r = results[split]
            print(f"{model_name:<15} {split:<5} {r['accuracy']:<8.4f} {r['roc_auc']:<8.4f} {r['pr_auc']:<8.4f}")
    
    print(f"\nCheckpoint vs Evaluation Comparison:")
    print(f"{'Model':<15} {'Split':<5} {'Checkpoint':<10} {'Evaluated':<10} {'Match':<6}")
    print(f"{'-'*60}")
    
    for model_name, results in valid_results.items():
        # Check validation accuracy
        ckpt_val = results['checkpoint_val_acc']
        eval_val = results['val']['accuracy']
        val_match = "✓" if abs(ckpt_val - eval_val) < 0.001 else "✗"
        
        # Check test accuracy  
        ckpt_test = results['checkpoint_test_acc']
        eval_test = results['test']['accuracy']
        test_match = "✓" if abs(ckpt_test - eval_test) < 0.001 else "✗"
        
        print(f"{model_name:<15} {'val':<5} {ckpt_val:<10.4f} {eval_val:<10.4f} {val_match:<6}")
        print(f"{model_name:<15} {'test':<5} {ckpt_test:<10.4f} {eval_test:<10.4f} {test_match:<6}")

def find_latest_checkpoint(dataset_size, approach):
    """Find the latest checkpoint for a given dataset size and approach."""
    
    # Pattern to match checkpoint directories
    pattern = f"./checkpoints/run_*_{dataset_size}_{approach}"
    
    # Find all matching directories
    dirs = glob.glob(pattern)
    
    if not dirs:
        return None
    
    # Sort by modification time, get the latest
    latest_dir = max(dirs, key=os.path.getmtime)
    
    # Look for the best model file in this directory
    model_file = f"best_model_{dataset_size}_{approach}.pt"
    checkpoint_path = os.path.join(latest_dir, model_file)
    
    if os.path.exists(checkpoint_path):
        return checkpoint_path
    else:
        return None

def main():
    """Main evaluation function."""
    
    parser = argparse.ArgumentParser(description='Plot ROC curves for Trompt models')
    parser.add_argument('--dataset_size', type=str, choices=['10k', '100k', 'full', 'all'], 
                       help='Dataset size to plot (10k, 100k, full, or all). "all" creates separate plots by approach. If not specified, plots all available.')
    args = parser.parse_args()
    
    print("TROMPT MODEL EVALUATION")
    print("="*80)
    
    # Define models to find based on argument
    if args.dataset_size and args.dataset_size != 'all':
        model_configs = [
            (args.dataset_size, 'realistic'),
            (args.dataset_size, 'consistent'),
        ]
        print(f"Looking for {args.dataset_size} models only...")
    else:
        model_configs = [
            ('10k', 'realistic'),
            ('10k', 'consistent'), 
            ('100k', 'realistic'),
            ('100k', 'consistent'),
            ('full', 'realistic'),
            ('full', 'consistent'),
        ]
        if args.dataset_size == 'all':
            print("Looking for all models to create approach-based plots...")
        else:
            print("Looking for all models...")
    
    # Find latest checkpoints automatically
    models = {}
    for dataset_size, approach in model_configs:
        model_name = f"{dataset_size}_{approach}"
        checkpoint_path = find_latest_checkpoint(dataset_size, approach)
        
        if checkpoint_path:
            models[model_name] = checkpoint_path
            print(f"Found {model_name}: {checkpoint_path}")
        else:
            print(f"No checkpoint found for {model_name}")
    
    print(f"\nTotal checkpoints found: {len(models)}")
    
    if not models:
        print("No model checkpoints found!")
        return
    
    # Evaluate all found models
    all_results = {}
    for model_name, checkpoint_path in models.items():
        result = load_and_evaluate_model(checkpoint_path, model_name)
        all_results[model_name] = result
    
    # Create plots
    create_plots(all_results, args.dataset_size)
    
    print(f"\nEVALUATION COMPLETE!")

if __name__ == "__main__":
    main()