import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from sklearn.metrics import roc_curve, auc, accuracy_score, roc_auc_score, confusion_matrix, precision_recall_curve
from tqdm import tqdm
import torch.nn.functional as F
import torch_frame
import seaborn as sns
import glob
from pathlib import Path

from torch_frame.data import DataLoader
from torch_frame.datasets import AndroidSecurity
from torch_frame.nn import Trompt

class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def setup_logging():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'multi_evaluation_log_{timestamp}.txt'
    sys.stdout = Logger(log_filename)
    return log_filename

def load_dataset_for_model(model_size, approach='realistic'):
    """Load dataset using the SAME approach as training script."""
    print(f"\nDEBUG: Loading dataset for {model_size} model with {approach} approach...")
    
    # Load indices for the specific model size
    indices_dir = 'indices'
    if model_size == '10k':
        train_indices = np.load(os.path.join(indices_dir, 'train_indices_10000.npy'))
        val_indices = np.load(os.path.join(indices_dir, 'val_indices_10000.npy'))
        test_indices = np.load(os.path.join(indices_dir, 'test_indices_10000.npy'))
        print(f"Loaded 10k splits:\nTrain: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
    elif model_size == '100k':
        train_indices = np.load(os.path.join(indices_dir, 'train_indices_100000.npy'))
        val_indices = np.load(os.path.join(indices_dir, 'val_indices_100000.npy'))
        test_indices = np.load(os.path.join(indices_dir, 'test_indices_100000.npy'))
        print(f"Loaded 100k splits:\nTrain: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
    else:  # full dataset
        # For full dataset, use AndroidSecurity's built-in splits like training script does
        data_dir = os.path.join(os.getcwd(), "data", "android_security")
        full_dataset = AndroidSecurity(root=data_dir)
        with torch.device('cpu'):
            full_dataset.materialize()
        
        train_dataset = full_dataset[full_dataset.train_indices]
        val_dataset = full_dataset[full_dataset.val_indices] 
        test_dataset = full_dataset[full_dataset.test_indices]
        
        return val_dataset, test_dataset

    # *** USE THE SAME DATA LOADING AS TRAINING SCRIPT ***
    
    # Define features (same as training)
    SELECTED_FEATURES = [
        'ContentRating', 'Genre', 'CurrentVersion', 'AndroidVersion', 
        'DeveloperCategory', 'lowest_android_version', 'highest_android_version',
        'privacy_policy_link', 'developer_website', 'days_since_last_update',
        'isSpamming', 'max_downloads_log', 'LenWhatsNew', 'PHONE',
        'OneStarRatings', 'developer_address', 'FourStarRatings', 'intent',
        'ReviewsAverage', 'STORAGE', 'LastUpdated', 'TwoStarRatings',
        'LOCATION', 'FiveStarRatings', 'ThreeStarRatings'
    ]
    
    # Load data using same approach as training
    data_dir = os.path.join(os.getcwd(), "data", "android_security")
    csv_path = os.path.join(data_dir, 'corrected_permacts.csv')
    
    print(f"Loading CSV from: {csv_path}")
    df = pd.read_csv(csv_path, usecols=SELECTED_FEATURES + ['status'])
    df.index = np.arange(len(df))
    
    print(f"Loaded dataframe with shape: {df.shape}")
    print(f"Index range: {df.index.min()} to {df.index.max()}")
    
    # Verify indices are valid
    max_index = max(train_indices.max(), val_indices.max(), test_indices.max())
    if max_index >= len(df):
        raise ValueError(f"Index out of bounds: max index {max_index}, dataset size {len(df)}")
    
    # Create splits using the SAME approach as training
    train_df = df.loc[train_indices].copy().dropna()
    val_df = df.loc[val_indices].copy().dropna()
    test_df = df.loc[test_indices].copy().dropna()
    
    print(f"Split sizes after dropping NaNs:")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Get column type mappings from AndroidSecurity (but don't use its data)
    android_dataset = AndroidSecurity(root=data_dir)
    col_to_stype = android_dataset.col_to_stype
    
    # Import Dataset class and DatasetWithCustomStats
    from torch_frame.data import Dataset
    from torch_frame.data.stats import StatType
    
    # Need to recreate DatasetWithCustomStats class
    class DatasetWithCustomStats(Dataset):
        """Dataset that allows setting custom col_stats."""
        def __init__(self, df, col_to_stype, target_col, custom_col_stats=None, custom_col_names_dict=None):
            super().__init__(df, col_to_stype, target_col)
            if custom_col_stats is not None:
                self._custom_col_stats = custom_col_stats
            if custom_col_names_dict is not None:
                self._custom_col_names_dict = custom_col_names_dict
        
        @property 
        def col_stats(self):
            if hasattr(self, '_custom_col_stats'):
                return self._custom_col_stats
            return super().col_stats
        
        @property
        def col_names_dict(self):
            """Access col_names_dict through tensor_frame after materialization"""
            if hasattr(self, '_custom_col_names_dict'):
                return self._custom_col_names_dict
            elif hasattr(self, 'tensor_frame'):
                return self.tensor_frame.col_names_dict
            else:
                return self.convert_to_tensor_frame.col_names_dict
    
    # Create datasets using the same approach as training
    if approach == 'realistic':
        print("Using REALISTIC vocabulary (training split only)")
        
        train_dataset = Dataset(train_df, col_to_stype, target_col='status')
        val_dataset = Dataset(val_df, col_to_stype, target_col='status')
        test_dataset = Dataset(test_df, col_to_stype, target_col='status')
        
        # Materialize datasets
        train_dataset.materialize()
        val_dataset.materialize()
        test_dataset.materialize()
        
        # Use training dataset's vocabularies for all
        col_stats = train_dataset.col_stats
        
        # FIX: Get col_names_dict from the correct path (use tensor_frame)
        col_names_dict = train_dataset.tensor_frame.col_names_dict
        
    else:  # approach == 'consistent'
        print("Using CONSISTENT vocabulary (full dataset)")
        
        # First materialize full dataset to get complete vocabularies
        with torch.device('cpu'):
            android_dataset.materialize()
        
        # Get complete vocabularies from full dataset
        full_col_stats = android_dataset.col_stats.copy()
        full_col_names_dict = android_dataset.col_names_dict.copy()
        
        # Create datasets with custom col_stats and col_names_dict
        train_dataset = DatasetWithCustomStats(train_df, col_to_stype, target_col='status', 
                                             custom_col_stats=full_col_stats, 
                                             custom_col_names_dict=full_col_names_dict)
        val_dataset = DatasetWithCustomStats(val_df, col_to_stype, target_col='status', 
                                           custom_col_stats=full_col_stats,
                                           custom_col_names_dict=full_col_names_dict)
        test_dataset = DatasetWithCustomStats(test_df, col_to_stype, target_col='status', 
                                            custom_col_stats=full_col_stats,
                                            custom_col_names_dict=full_col_names_dict)
        
        # Now materialize with the full vocabularies
        train_dataset.materialize()
        val_dataset.materialize()
        test_dataset.materialize()
        
        col_stats = full_col_stats
        col_names_dict = full_col_names_dict
    
    # Print dataset stats for debugging
    print(f"Final dataset stats for {model_size} ({approach}):")
    print(f"Val dataset shape: {val_dataset.df.shape}")
    print(f"Test dataset shape: {test_dataset.df.shape}")
    print(f"Col names dict keys: {list(col_names_dict.keys())}")
    print(f"Col stats keys: {list(col_stats.keys())}")
    
    # Debug vocabulary sizes
    total_categories = 0
    for col_name, stats in col_stats.items():
        if col_to_stype[col_name] == torch_frame.categorical:
            if StatType.COUNT in stats:
                n_cats = len(stats[StatType.COUNT][0])
                total_categories += n_cats
                print(f"  {col_name}: {n_cats} categories")
    
    print(f"Total categorical vocabulary size: {total_categories}")
    
    return val_dataset, test_dataset

def find_latest_model_checkpoints(checkpoint_base_dir='./checkpoints'):
    """Find the latest model checkpoints for each dataset size and approach combination."""
    models = {}
    
    if not os.path.exists(checkpoint_base_dir):
        print(f"Checkpoint directory {checkpoint_base_dir} not found")
        return models
    
    # Look for run directories with the new naming pattern
    run_dirs = [d for d in os.listdir(checkpoint_base_dir) if d.startswith('run_')]
    print(f"DEBUG: Found {len(run_dirs)} run directories")
    
    # Group runs by dataset size and approach
    run_groups = {}
    for run_dir in run_dirs:
        parts = run_dir.split('_')
        
        # Handle the pattern: run_YYYYMMDD_HHMMSS_size_approach
        if len(parts) >= 5:  # run_date_time_size_approach
            dataset_size = parts[3]
            approach = parts[4]
            key = f"{dataset_size}_{approach}"
            
            if key not in run_groups:
                run_groups[key] = []
            run_groups[key].append(run_dir)
    
    print(f"DEBUG: Found run groups: {list(run_groups.keys())}")
    
    # For each group, find the latest run and its best model
    for key, runs in run_groups.items():
        dataset_size, approach = key.split('_')
        
        # Sort runs by timestamp (latest first)
        runs.sort(reverse=True)
        
        for run_dir in runs:
            run_path = os.path.join(checkpoint_base_dir, run_dir)
            
            # Look for model files
            model_pattern = f'best_model_{dataset_size}_{approach}.pt'
            model_files = glob.glob(os.path.join(run_path, model_pattern))
            
            if model_files:
                model_path = model_files[0]  # Take the first match
                models[key] = {
                    'path': model_path,
                    'dataset_size': dataset_size,
                    'approach': approach,
                    'run_dir': run_dir
                }
                print(f"Found latest model: {key} -> {model_path}")
                break
    
    return models

def load_model_checkpoint(model_info):
    """Load model with architecture matching the checkpoint."""
    model_path = model_info['path']
    dataset_size = model_info['dataset_size']
    approach = model_info['approach']
    
    print(f"Loading checkpoint: {model_path}")
    
    # FIX: Load checkpoint with weights_only=False due to numpy scalars
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    
    # Load dataset with appropriate vocabulary  
    val_dataset, test_dataset = load_dataset_for_model(dataset_size, approach)
    
    # Create model with correct architecture
    if 'config' in checkpoint:
        config = checkpoint['config']
        channels = config.get('channels', 48 if dataset_size == '10k' else (72 if dataset_size == '100k' else 96))
        num_prompts = config.get('num_prompts', channels)
        num_layers = config.get('num_layers', 8)
        
        print(f"Loaded config from checkpoint: channels={channels}, num_prompts={num_prompts}, num_layers={num_layers}")
    else:
        # Fallback to defaults based on dataset size
        print("No config found in checkpoint, using defaults...")
        if dataset_size == '10k':
            channels, num_prompts = 48, 48
        elif dataset_size == '100k':
            channels, num_prompts = 72, 72
        else:  # full
            channels, num_prompts = 96, 96
        num_layers = 8
    
    # FIX: Get col_names_dict using the correct method
    if hasattr(val_dataset, 'col_names_dict'):
        col_names_dict = val_dataset.col_names_dict
    elif hasattr(val_dataset, 'tensor_frame'):
        col_names_dict = val_dataset.tensor_frame.col_names_dict
    else:
        col_names_dict = val_dataset.convert_to_tensor_frame.col_names_dict
    
    model = Trompt(
        channels=channels,
        num_prompts=num_prompts,
        num_layers=num_layers,
        out_channels=2,
        col_stats=val_dataset.col_stats,
        col_names_dict=col_names_dict
    )
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Successfully loaded {dataset_size}_{approach} model!")
    
    return model, val_dataset, test_dataset

@torch.no_grad()
def evaluate_model(model, val_dataset, test_dataset, device, model_name):
    """Evaluate a single model and return metrics."""
    model.eval()
    model = model.to(device)
    results = {}
    
    print(f"\n=== Evaluating {model_name} ===")
    
    # Create data loaders
    loader_kwargs = {
        'batch_size': 32,
        'pin_memory': True,
        'num_workers': 0,
    }
    
    val_loader = DataLoader(val_dataset.tensor_frame, **loader_kwargs)
    test_loader = DataLoader(test_dataset.tensor_frame, **loader_kwargs)
    
    for split_name, loader in [("val", val_loader), ("test", test_loader)]:
        y_true = []
        y_pred_probs = []
        
        for tf in tqdm(loader, desc=f"Evaluating {split_name}"):
            tf = tf.to(device)
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                out = model(tf)  # [batch_size, num_layers, num_classes]
                
                # Store ground truth
                y_true.append(tf.y.cpu())
                
                # Average across layers for final prediction
                avg_probs = torch.softmax(out, dim=-1).mean(dim=1)
                y_pred_probs.append(avg_probs[:, 1].cpu())  # Positive class probability
        
        # Concatenate all predictions
        y_true = torch.cat(y_true).numpy()
        y_pred_probs = torch.cat(y_pred_probs).numpy()
        y_pred = (y_pred_probs > 0.5).astype(int)
        
        # Calculate metrics
        fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
        roc_auc = auc(fpr, tpr)
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred_probs)
        pr_auc = auc(recall, precision)
        
        accuracy = accuracy_score(y_true, y_pred)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        precision_score = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_score = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision_score * recall_score) / (precision_score + recall_score) if (precision_score + recall_score) > 0 else 0
        
        results[split_name] = {
            'fpr': fpr,
            'tpr': tpr,
            'precision': precision,
            'recall': recall,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'accuracy': accuracy,
            'precision_score': precision_score,
            'recall_score': recall_score,
            'f1_score': f1_score,
            'y_true': y_true,
            'y_pred_probs': y_pred_probs,
            'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
        }
        
        print(f"{split_name.upper()} Results:")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  PR-AUC: {pr_auc:.4f}")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision_score:.4f}")
        print(f"  Recall: {recall_score:.4f}")
        print(f"  F1-Score: {f1_score:.4f}")
    
    return results

def create_comprehensive_comparison_plots(all_results, timestamp):
    """Create comprehensive comparison plots showing both dataset sizes and approaches."""
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with 2x2 subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Define colors and line styles for different combinations
    colors = {'10k': '#1f77b4', '100k': '#ff7f0e', 'full': '#2ca02c'}
    line_styles = {'realistic': '-', 'consistent': '--'}
    
    # Sort results for consistent ordering
    dataset_order = ['10k', '100k', 'full']
    approach_order = ['realistic', 'consistent']
    
    # ROC Curves - Validation
    for dataset_size in dataset_order:
        for approach in approach_order:
            key = f"{dataset_size}_{approach}"
            if key in all_results:
                results = all_results[key]['val']
                label = f'{dataset_size} {approach} (AUC={results["roc_auc"]:.3f})'
                ax1.plot(results['fpr'], results['tpr'], 
                        color=colors[dataset_size], 
                        linestyle=line_styles[approach],
                        label=label, linewidth=2)
    
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curves - Validation Set', fontsize=14, pad=15)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # ROC Curves - Test
    for dataset_size in dataset_order:
        for approach in approach_order:
            key = f"{dataset_size}_{approach}"
            if key in all_results:
                results = all_results[key]['test']
                label = f'{dataset_size} {approach} (AUC={results["roc_auc"]:.3f})'
                ax2.plot(results['fpr'], results['tpr'], 
                        color=colors[dataset_size], 
                        linestyle=line_styles[approach],
                        label=label, linewidth=2)
    
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curves - Test Set', fontsize=14, pad=15)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Precision-Recall Curves - Validation
    for dataset_size in dataset_order:
        for approach in approach_order:
            key = f"{dataset_size}_{approach}"
            if key in all_results:
                results = all_results[key]['val']
                label = f'{dataset_size} {approach} (AUC={results["pr_auc"]:.3f})'
                ax3.plot(results['recall'], results['precision'], 
                        color=colors[dataset_size], 
                        linestyle=line_styles[approach],
                        label=label, linewidth=2)
    
    ax3.set_xlabel('Recall')
    ax3.set_ylabel('Precision')
    ax3.set_title('Precision-Recall Curves - Validation Set', fontsize=14, pad=15)
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # Precision-Recall Curves - Test
    for dataset_size in dataset_order:
        for approach in approach_order:
            key = f"{dataset_size}_{approach}"
            if key in all_results:
                results = all_results[key]['test']
                label = f'{dataset_size} {approach} (AUC={results["pr_auc"]:.3f})'
                ax4.plot(results['recall'], results['precision'], 
                        color=colors[dataset_size], 
                        linestyle=line_styles[approach],
                        label=label, linewidth=2)
    
    ax4.set_xlabel('Recall')
    ax4.set_ylabel('Precision')
    ax4.set_title('Precision-Recall Curves - Test Set', fontsize=14, pad=15)
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'comprehensive_model_comparison_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create metrics comparison bar chart
    create_metrics_comparison_chart(all_results, timestamp)

def create_metrics_comparison_chart(all_results, timestamp):
    """Create a comprehensive metrics comparison chart."""
    
    metrics = ['roc_auc', 'pr_auc', 'accuracy', 'f1_score']
    metric_names = ['ROC-AUC', 'PR-AUC', 'Accuracy', 'F1-Score']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    dataset_sizes = ['10k', '100k', 'full']
    approaches = ['realistic', 'consistent']
    
    for i, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        # Prepare data for grouped bar chart
        x_labels = []
        val_realistic = []
        val_consistent = []
        test_realistic = []
        test_consistent = []
        
        for dataset_size in dataset_sizes:
            realistic_key = f"{dataset_size}_realistic"
            consistent_key = f"{dataset_size}_consistent"
            
            x_labels.append(dataset_size)
            
            # Get values or None if not available
            val_realistic.append(all_results[realistic_key]['val'][metric] if realistic_key in all_results else 0)
            val_consistent.append(all_results[consistent_key]['val'][metric] if consistent_key in all_results else 0)
            test_realistic.append(all_results[realistic_key]['test'][metric] if realistic_key in all_results else 0)
            test_consistent.append(all_results[consistent_key]['test'][metric] if consistent_key in all_results else 0)
        
        x = np.arange(len(x_labels))
        width = 0.2
        
        # Plot bars
        axes[i].bar(x - 1.5*width, val_realistic, width, label='Val Realistic', alpha=0.8, color='skyblue')
        axes[i].bar(x - 0.5*width, val_consistent, width, label='Val Consistent', alpha=0.8, color='lightcoral')
        axes[i].bar(x + 0.5*width, test_realistic, width, label='Test Realistic', alpha=0.8, color='darkblue')
        axes[i].bar(x + 1.5*width, test_consistent, width, label='Test Consistent', alpha=0.8, color='darkred')
        
        axes[i].set_xlabel('Dataset Size')
        axes[i].set_ylabel(metric_name)
        axes[i].set_title(f'{metric_name} Comparison', fontsize=12, pad=10)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(x_labels)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for j, (vr, vc, tr, tc) in enumerate(zip(val_realistic, val_consistent, test_realistic, test_consistent)):
            if vr > 0:
                axes[i].text(j - 1.5*width, vr + 0.005, f'{vr:.3f}', ha='center', va='bottom', fontsize=8)
            if vc > 0:
                axes[i].text(j - 0.5*width, vc + 0.005, f'{vc:.3f}', ha='center', va='bottom', fontsize=8)
            if tr > 0:
                axes[i].text(j + 0.5*width, tr + 0.005, f'{tr:.3f}', ha='center', va='bottom', fontsize=8)
            if tc > 0:
                axes[i].text(j + 1.5*width, tc + 0.005, f'{tc:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'comprehensive_metrics_comparison_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_summary_table(all_results, timestamp):
    """Create a comprehensive summary table."""
    
    # Prepare data for DataFrame
    data = []
    for model_key, results in all_results.items():
        dataset_size, approach = model_key.split('_')
        
        for split in ['val', 'test']:
            row = {
                'Dataset_Size': dataset_size,
                'Approach': approach,
                'Split': split.capitalize(),
                'ROC-AUC': f"{results[split]['roc_auc']:.4f}",
                'PR-AUC': f"{results[split]['pr_auc']:.4f}",
                'Accuracy': f"{results[split]['accuracy']:.4f}",
                'Precision': f"{results[split]['precision_score']:.4f}",
                'Recall': f"{results[split]['recall_score']:.4f}",
                'F1-Score': f"{results[split]['f1_score']:.4f}",
                'TP': results[split]['confusion_matrix']['tp'],
                'TN': results[split]['confusion_matrix']['tn'],
                'FP': results[split]['confusion_matrix']['fp'],
                'FN': results[split]['confusion_matrix']['fn']
            }
            data.append(row)
    
    df = pd.DataFrame(data)
    
    # Save to CSV
    csv_filename = f'comprehensive_model_results_{timestamp}.csv'
    df.to_csv(csv_filename, index=False)
    print(f"\nSummary table saved to: {csv_filename}")
    
    # Print formatted table
    print("\n" + "="*100)
    print("COMPREHENSIVE MODEL COMPARISON SUMMARY")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100)
    
    # Print approach comparisons for each dataset size
    print("\nAPPROACH COMPARISONS BY DATASET SIZE:")
    print("-" * 50)
    
    dataset_sizes = ['10k', '100k', 'full']
    for dataset_size in dataset_sizes:
        realistic_key = f"{dataset_size}_realistic"
        consistent_key = f"{dataset_size}_consistent"
        
        if realistic_key in all_results and consistent_key in all_results:
            print(f"\n{dataset_size.upper()} Dataset:")
            for split in ['val', 'test']:
                realistic_auc = all_results[realistic_key][split]['roc_auc']
                consistent_auc = all_results[consistent_key][split]['roc_auc']
                improvement = consistent_auc - realistic_auc
                print(f"  {split.upper()} ROC-AUC: Realistic {realistic_auc:.4f} vs Consistent {consistent_auc:.4f} ({improvement:+.4f})")
    
    return df

def main():
    log_filename = setup_logging()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    try:
        # Find all latest model checkpoints
        model_checkpoints = find_latest_model_checkpoints()
        
        if not model_checkpoints:
            print("No model checkpoints found!")
            return
        
        print(f"\nFound {len(model_checkpoints)} models to evaluate:")
        for key, info in model_checkpoints.items():
            print(f"  {key}: {info['path']}")
        
        # Filter out full models since we don't have indices for them
        filtered_checkpoints = {k: v for k, v in model_checkpoints.items() if not k.startswith('full_')}
        
        if len(filtered_checkpoints) != len(model_checkpoints):
            skipped = [k for k in model_checkpoints.keys() if k.startswith('full_')]
            print(f"\nSkipping full dataset models (no indices available): {skipped}")
            
        # Evaluate all models
        all_results = {}
        
        for model_key, model_info in filtered_checkpoints.items():
            try:
                print(f"\n{'='*60}")
                print(f"EVALUATING {model_key.upper()}")
                print(f"{'='*60}")
                
                model, val_dataset, test_dataset = load_model_checkpoint(model_info)
                results = evaluate_model(model, val_dataset, test_dataset, device, model_key)
                all_results[model_key] = results
                
                # Clean up memory
                del model
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"Error evaluating {model_key} model: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if not all_results:
            print("No models were successfully evaluated!")
            return
        
        # Create comprehensive comparison plots and summary
        print(f"\n{'='*80}")
        print("CREATING COMPREHENSIVE COMPARISON PLOTS AND SUMMARY")
        print(f"{'='*80}")
        
        create_comprehensive_comparison_plots(all_results, timestamp)
        summary_df = create_summary_table(all_results, timestamp)
        
        print(f"\nComprehensive evaluation completed!")
        print(f"Results saved with timestamp: {timestamp}")
        
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        if hasattr(sys.stdout, 'terminal'):
            sys.stdout = sys.stdout.terminal
            print(f"Evaluation log saved to: {log_filename}")

if __name__ == "__main__":
    main()