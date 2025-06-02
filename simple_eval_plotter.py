#!/usr/bin/env python3
"""Plotting script that ACTUALLY works with saved vocabularies."""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve, auc, accuracy_score, roc_auc_score, precision_recall_curve
from tqdm import tqdm
import torch.nn.functional as F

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

def evaluate_model_on_dataset(model, dataset, device):
    """Evaluate model and return metrics."""
    
    model.eval()
    tensor_frame = dataset.tensor_frame
    
    with torch.no_grad():
        out = model(tensor_frame.to(device))
        # Average predictions across layers and get probabilities
        probs = F.softmax(out.mean(dim=1), dim=1)[:, 1].cpu().numpy()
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
        
        # Check if we have the saved vocabularies
        if 'col_stats' not in checkpoint or 'col_names_dict' not in checkpoint:
            print(f"ERROR: {model_name} checkpoint missing vocabulary data!")
            print("This checkpoint was saved with the old script. Please retrain this model.")
            return None
        
        config = checkpoint['config']
        col_stats = checkpoint['col_stats']
        col_names_dict = checkpoint['col_names_dict']
        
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

def create_plots(all_results):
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
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # ROC - Validation Set
    ax1.set_title('ROC Curves - Validation Set', fontsize=14, fontweight='bold')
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
    ax2.set_title('ROC Curves - Test Set', fontsize=14, fontweight='bold')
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
    plt.savefig('trompt_roc_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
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
    
    import glob
    import os
    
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
    
    print("TROMPT MODEL EVALUATION")
    print("="*80)
    
    # Define models to find
    model_configs = [
        ('10k', 'realistic'),
        ('10k', 'consistent'), 
        ('100k', 'realistic'),
        ('100k', 'consistent'),
        ('full', 'realistic'),
        ('full', 'consistent'),
    ]
    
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
    create_plots(all_results)
    
    print(f"\nEVALUATION COMPLETE!")
    print(f"Plot saved as: trompt_roc_curves.png")

if __name__ == "__main__":
    main()