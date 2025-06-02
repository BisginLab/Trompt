"""Evaluation script that handles both vocabulary approaches."""
import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from sklearn.metrics import roc_curve, auc, accuracy_score, confusion_matrix, precision_recall_curve
from tqdm import tqdm
import torch.nn.functional as F
import torch_frame
import seaborn as sns
from pathlib import Path

from torch_frame.data import DataLoader
from torch_frame.datasets import AndroidSecurity
from torch_frame.nn import Trompt
from torch_frame.data import Dataset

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
    log_filename = f'dual_vocabulary_evaluation_{timestamp}.txt'
    sys.stdout = Logger(log_filename)
    return log_filename

def find_dual_vocabulary_models(checkpoint_base_dir='./checkpoints'):
    """Find models trained with both vocabulary approaches."""
    models = {'realistic': {}, 'consistent': {}}
    
    if not os.path.exists(checkpoint_base_dir):
        print(f"Checkpoint directory {checkpoint_base_dir} not found")
        return models
    
    # Look for run directories with vocabulary approach markers
    for item in os.listdir(checkpoint_base_dir):
        if not item.startswith('run_'):
            continue
            
        run_path = os.path.join(checkpoint_base_dir, item)
        if not os.path.isdir(run_path):
            continue
            
        # Check for model files with vocabulary approach in name
        for model_file in os.listdir(run_path):
            if not (model_file.startswith('best_model_') and model_file.endswith('.pt')):
                continue
                
            # Extract dataset size and approach from filename
            # Expected format: best_model_{size}_{approach}.pt
            parts = model_file.replace('best_model_', '').replace('.pt', '').split('_')
            
            if len(parts) >= 2:
                size = parts[0]  # e.g., '10k', '100k', 'full'
                approach = parts[1]  # e.g., 'realistic', 'consistent'
                
                if approach in ['realistic', 'consistent']:
                    model_path = os.path.join(run_path, model_file)
                    models[approach][size] = model_path
                    print(f"Found {approach} {size} model: {model_path}")
    
    return models

def load_dataset_for_evaluation(dataset_size, approach, data_dir='data/android_security', indices_dir='indices'):
    """Load dataset with the correct vocabulary approach for evaluation."""
    
    SELECTED_FEATURES = [
        'ContentRating', 'Genre', 'CurrentVersion', 'AndroidVersion', 
        'DeveloperCategory', 'lowest_android_version', 'highest_android_version',
        'privacy_policy_link', 'developer_website', 'days_since_last_update',
        'isSpamming', 'max_downloads_log', 'LenWhatsNew', 'PHONE',
        'OneStarRatings', 'developer_address', 'FourStarRatings', 'intent',
        'ReviewsAverage', 'STORAGE', 'LastUpdated', 'TwoStarRatings',
        'LOCATION', 'FiveStarRatings', 'ThreeStarRatings'
    ]
    
    if dataset_size == 'full':
        # For full dataset, use AndroidSecurity class directly
        full_dataset = AndroidSecurity(root=data_dir)
        with torch.device('cpu'):
            full_dataset.materialize()
        
        val_dataset = full_dataset[full_dataset.val_indices]
        test_dataset = full_dataset[full_dataset.test_indices]
        return val_dataset, test_dataset, full_dataset.col_stats, full_dataset.col_names_dict
    
    # Load indices for subset datasets
    if dataset_size == '10k':
        train_indices = np.load(os.path.join(indices_dir, 'train_indices_10000.npy'))
        val_indices = np.load(os.path.join(indices_dir, 'val_indices_10000.npy'))
        test_indices = np.load(os.path.join(indices_dir, 'test_indices_10000.npy'))
    elif dataset_size == '100k':
        train_indices = np.load(os.path.join(indices_dir, 'train_indices_100000.npy'))
        val_indices = np.load(os.path.join(indices_dir, 'val_indices_100000.npy'))
        test_indices = np.load(os.path.join(indices_dir, 'test_indices_100000.npy'))
    
    # Load and preprocess data
    csv_path = os.path.join(data_dir, 'corrected_permacts.csv')
    df = pd.read_csv(csv_path, usecols=SELECTED_FEATURES + ['status'])
    df.index = np.arange(len(df))
    
    train_df = df.loc[train_indices].copy().dropna()
    val_df = df.loc[val_indices].copy().dropna()
    test_df = df.loc[test_indices].copy().dropna()
    
    # Get column mappings
    full_dataset = AndroidSecurity(root=data_dir)
    col_to_stype = full_dataset.col_to_stype
    
    if approach == 'realistic':
        # Use only training split vocabulary
        train_dataset = Dataset(train_df, col_to_stype, target_col='status')
        val_dataset = Dataset(val_df, col_to_stype, target_col='status')
        test_dataset = Dataset(test_df, col_to_stype, target_col='status')
        
        # Override with full vocabularies before materialization
        train_dataset.col_stats = full_col_stats
        val_dataset.col_stats = full_col_stats
        test_dataset.col_stats = full_col_stats
        
        train_dataset.materialize()
        val_dataset.materialize()
        test_dataset.materialize()
        
        col_stats = full_col_stats
        col_names_dict = full_col_names_dict
    
    return val_dataset, test_dataset, col_stats, col_names_dict

def load_and_evaluate_model(model_path, dataset_size, approach, device):
    """Load a model and evaluate it with the correct dataset configuration."""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING {dataset_size.upper()} MODEL - {approach.upper()} VOCABULARY")
    print(f"{'='*60}")
    
    # Load checkpoint to get model configuration
    checkpoint = torch.load(model_path, map_location='cpu')
    
    if 'config' in checkpoint:
        config = checkpoint['config']
        channels = config['channels']
        num_prompts = config['num_prompts']
        num_layers = config['num_layers']
        total_categories = config.get('total_categories', 'unknown')
        print(f"Loaded config: channels={channels}, num_prompts={num_prompts}, categories={total_categories}")
    else:
        # Fallback configuration based on dataset size
        if dataset_size == '10k':
            channels, num_prompts, num_layers = 48, 48, 8
        elif dataset_size == '100k':
            channels, num_prompts, num_layers = 72, 72, 8
        else:  # full
            channels, num_prompts, num_layers = 96, 96, 8
        print(f"Using fallback config: channels={channels}, num_prompts={num_prompts}")
    
    # Load dataset with the correct vocabulary approach
    val_dataset, test_dataset, col_stats, col_names_dict = \
        load_dataset_for_evaluation(dataset_size, approach)
    
    # Create model with the correct configuration
    model = Trompt(
        channels=channels,
        out_channels=2,
        num_prompts=num_prompts,
        num_layers=num_layers,
        col_stats=col_stats,
        col_names_dict=col_names_dict,
    ).to(device)
    
    # Load model weights
    try:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Successfully loaded {dataset_size} {approach} model!")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise
    
    # Create data loaders
    loader_kwargs = {'batch_size': 32, 'pin_memory': True}
    val_loader = DataLoader(val_dataset.tensor_frame, **loader_kwargs)
    test_loader = DataLoader(test_dataset.tensor_frame, **loader_kwargs)
    
    # Evaluate model
    results = evaluate_model_detailed(model, val_loader, test_loader, device, f"{dataset_size}_{approach}")
    
    # Add metadata
    results['dataset_size'] = dataset_size
    results['approach'] = approach
    results['model_path'] = model_path
    results['total_categories'] = checkpoint.get('config', {}).get('total_categories', 'unknown')
    
    return results

@torch.no_grad()
def evaluate_model_detailed(model, val_loader, test_loader, device, model_name):
    """Evaluate a model and return detailed metrics."""
    model.eval()
    results = {}
    
    for split_name, loader in [("val", val_loader), ("test", test_loader)]:
        y_true = []
        y_pred_probs = []
        
        for tf in tqdm(loader, desc=f"Evaluating {split_name}"):
            tf = tf.to(device)
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                out = model(tf)  # [batch_size, num_layers, num_classes]
                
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
            'fpr': fpr, 'tpr': tpr, 'precision': precision, 'recall': recall,
            'roc_auc': roc_auc, 'pr_auc': pr_auc, 'accuracy': accuracy,
            'precision_score': precision_score, 'recall_score': recall_score, 'f1_score': f1_score,
            'y_true': y_true, 'y_pred_probs': y_pred_probs,
            'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
        }
        
        print(f"{split_name.upper()} Results:")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  PR-AUC: {pr_auc:.4f}")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1-Score: {f1_score:.4f}")
    
    return results

def create_dual_vocabulary_comparison_plots(all_results, timestamp):
    """Create comprehensive comparison plots for both vocabulary approaches."""
    
    # Set up plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Organize results by dataset size and approach
    dataset_sizes = sorted(set(r['dataset_size'] for r in all_results.values()))
    approaches = ['realistic', 'consistent']
    
    # 1. Side-by-side ROC curves for each dataset size
    fig, axes = plt.subplots(len(dataset_sizes), 2, figsize=(15, 5*len(dataset_sizes)))
    if len(dataset_sizes) == 1:
        axes = axes.reshape(1, -1)
    
    for i, size in enumerate(dataset_sizes):
        for j, split in enumerate(['val', 'test']):
            ax = axes[i, j]
            
            for approach in approaches:
                key = f"{size}_{approach}"
                if key in all_results:
                    result = all_results[key][split]
                    label = f"{approach} (AUC={result['roc_auc']:.3f})"
                    ax.plot(result['fpr'], result['tpr'], label=label, linewidth=2)
            
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{size.upper()} ROC Curves - {split.upper()} Set')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'dual_vocabulary_roc_curves_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Vocabulary impact comparison across dataset sizes
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    metrics = ['roc_auc', 'accuracy', 'f1_score', 'pr_auc']
    metric_names = ['ROC-AUC', 'Accuracy', 'F1-Score', 'PR-AUC']
    axes_list = [ax1, ax2, ax3, ax4]
    
    for ax, metric, metric_name in zip(axes_list, metrics, metric_names):
        realistic_vals = []
        consistent_vals = []
        realistic_tests = []
        consistent_tests = []
        
        for size in dataset_sizes:
            real_key = f"{size}_realistic"
            cons_key = f"{size}_consistent"
            
            if real_key in all_results and cons_key in all_results:
                realistic_vals.append(all_results[real_key]['val'][metric])
                consistent_vals.append(all_results[cons_key]['val'][metric])
                realistic_tests.append(all_results[real_key]['test'][metric])
                consistent_tests.append(all_results[cons_key]['test'][metric])
        
        x = np.arange(len(dataset_sizes))
        width = 0.35
        
        # Validation bars
        ax.bar(x - width/2, realistic_vals, width/2, label='Realistic Val', alpha=0.7, color='lightblue')
        ax.bar(x, consistent_vals, width/2, label='Consistent Val', alpha=0.7, color='lightcoral')
        
        # Test bars
        ax.bar(x - width/2 + width/2, realistic_tests, width/2, label='Realistic Test', alpha=0.9, color='blue')
        ax.bar(x + width/2, consistent_tests, width/2, label='Consistent Test', alpha=0.9, color='red')
        
        ax.set_xlabel('Dataset Size')
        ax.set_ylabel(metric_name)
        ax.set_title(f'{metric_name} Comparison Across Vocabulary Approaches')
        ax.set_xticks(x)
        ax.set_xticklabels(dataset_sizes)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add difference annotations
        for i, (rv, cv, rt, ct) in enumerate(zip(realistic_vals, consistent_vals, realistic_tests, consistent_tests)):
            val_diff = cv - rv
            test_diff = ct - rt
            ax.annotate(f'Δ{val_diff:+.3f}', xy=(i, max(rv, cv) + 0.01), ha='center', fontsize=8, color='orange')
            ax.annotate(f'Δ{test_diff:+.3f}', xy=(i, max(rt, ct) + 0.02), ha='center', fontsize=8, color='purple')
    
    plt.tight_layout()
    plt.savefig(f'dual_vocabulary_metrics_comparison_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Vocabulary coverage vs performance analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Collect data for analysis
    sizes = []
    coverage_ratios = []
    performance_differences = []
    category_counts_realistic = []
    category_counts_consistent = []
    
    for size in dataset_sizes:
        real_key = f"{size}_realistic"
        cons_key = f"{size}_consistent"
        
        if real_key in all_results and cons_key in all_results:
            real_cats = all_results[real_key]['total_categories']
            cons_cats = all_results[cons_key]['total_categories']
            
            if isinstance(real_cats, (int, float)) and isinstance(cons_cats, (int, float)):
                coverage_ratio = real_cats / cons_cats
                perf_diff = all_results[cons_key]['test']['roc_auc'] - all_results[real_key]['test']['roc_auc']
                
                sizes.append(size)
                coverage_ratios.append(coverage_ratio)
                performance_differences.append(perf_diff)
                category_counts_realistic.append(real_cats)
                category_counts_consistent.append(cons_cats)
    
    if coverage_ratios:
        # Plot 1: Vocabulary coverage vs performance difference
        ax1.scatter(coverage_ratios, performance_differences, s=100, alpha=0.7)
        for i, size in enumerate(sizes):
            ax1.annotate(size, (coverage_ratios[i], performance_differences[i]), 
                        xytext=(5, 5), textcoords='offset points')
        
        ax1.set_xlabel('Vocabulary Coverage Ratio (Realistic / Consistent)')
        ax1.set_ylabel('Performance Difference (Consistent - Realistic ROC-AUC)')
        ax1.set_title('Vocabulary Coverage vs Performance Impact')
        ax1.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Category counts comparison
        x = np.arange(len(sizes))
        width = 0.35
        
        ax2.bar(x - width/2, category_counts_realistic, width, label='Realistic', alpha=0.7)
        ax2.bar(x + width/2, category_counts_consistent, width, label='Consistent', alpha=0.7)
        
        ax2.set_xlabel('Dataset Size')
        ax2.set_ylabel('Total Categories')
        ax2.set_title('Category Count Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(sizes)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add percentage labels
        for i, (real, cons) in enumerate(zip(category_counts_realistic, category_counts_consistent)):
            percentage = (real / cons) * 100
            ax2.text(i, max(real, cons) + max(category_counts_consistent) * 0.02, 
                    f'{percentage:.1f}%', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'vocabulary_coverage_analysis_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_dual_vocabulary_summary_table(all_results, timestamp):
    """Create a comprehensive summary table for both vocabulary approaches."""
    
    data = []
    for model_key, results in all_results.items():
        dataset_size = results['dataset_size']
        approach = results['approach']
        
        for split in ['val', 'test']:
            row = {
                'Dataset_Size': dataset_size,
                'Vocabulary_Approach': approach,
                'Split': split.capitalize(),
                'ROC_AUC': f"{results[split]['roc_auc']:.4f}",
                'PR_AUC': f"{results[split]['pr_auc']:.4f}",
                'Accuracy': f"{results[split]['accuracy']:.4f}",
                'F1_Score': f"{results[split]['f1_score']:.4f}",
                'Precision': f"{results[split]['precision_score']:.4f}",
                'Recall': f"{results[split]['recall_score']:.4f}",
                'Total_Categories': results['total_categories']
            }
            data.append(row)
    
    df = pd.DataFrame(data)
    
    # Save detailed results
    csv_filename = f'dual_vocabulary_results_{timestamp}.csv'
    df.to_csv(csv_filename, index=False)
    
    # Create summary comparison table
    print("\n" + "="*120)
    print("DUAL VOCABULARY APPROACH COMPARISON SUMMARY")
    print("="*120)
    
    # Group by dataset size for easier comparison
    dataset_sizes = sorted(df['Dataset_Size'].unique())
    
    for size in dataset_sizes:
        print(f"\n{size.upper()} DATASET:")
        size_df = df[df['Dataset_Size'] == size]
        
        realistic_test = size_df[(size_df['Vocabulary_Approach'] == 'realistic') & (size_df['Split'] == 'Test')]
        consistent_test = size_df[(size_df['Vocabulary_Approach'] == 'consistent') & (size_df['Split'] == 'Test')]
        
        if not realistic_test.empty and not consistent_test.empty:
            real_row = realistic_test.iloc[0]
            cons_row = consistent_test.iloc[0]
            
            print(f"{'Metric':<15} {'Realistic':<12} {'Consistent':<12} {'Difference':<12} {'% Change':<10}")
            print("-" * 70)
            
            metrics = ['ROC_AUC', 'Accuracy', 'F1_Score', 'PR_AUC']
            for metric in metrics:
                real_val = float(real_row[metric])
                cons_val = float(cons_row[metric])
                diff = cons_val - real_val
                pct_change = (diff / real_val) * 100 if real_val != 0 else 0
                
                print(f"{metric:<15} {real_val:<12.4f} {cons_val:<12.4f} {diff:<12.4f} {pct_change:<10.2f}%")
            
            # Category comparison
            real_cats = real_row['Total_Categories']
            cons_cats = cons_row['Total_Categories']
            if isinstance(real_cats, (int, float)) and isinstance(cons_cats, (int, float)):
                coverage = (real_cats / cons_cats) * 100
                print(f"{'Categories':<15} {real_cats:<12} {cons_cats:<12} {cons_cats - real_cats:<12} {coverage - 100:<10.1f}%")
    
    print("\n" + "="*120)
    
    # Calculate overall insights
    print("\nKEY INSIGHTS:")
    
    # Find which approach generally performs better
    test_results = df[df['Split'] == 'Test']
    real_results = test_results[test_results['Vocabulary_Approach'] == 'realistic']
    cons_results = test_results[test_results['Vocabulary_Approach'] == 'consistent']
    
    if len(real_results) > 0 and len(cons_results) > 0:
        real_avg_auc = real_results['ROC_AUC'].astype(float).mean()
        cons_avg_auc = cons_results['ROC_AUC'].astype(float).mean()
        
        if cons_avg_auc > real_avg_auc:
            better_approach = "CONSISTENT vocabulary"
            improvement = cons_avg_auc - real_avg_auc
        else:
            better_approach = "REALISTIC vocabulary"
            improvement = real_avg_auc - cons_avg_auc
        
        print(f"• {better_approach} performs better on average (+{improvement:.4f} ROC-AUC)")
        
        if improvement > 0.01:
            print(f"• Vocabulary choice has SIGNIFICANT impact on performance")
        elif improvement > 0.005:
            print(f"• Vocabulary choice has MODERATE impact on performance")
        else:
            print(f"• Vocabulary choice has MINIMAL impact on performance")
    
    print(f"\nDetailed results saved to: {csv_filename}")
    return df

def main():
    log_filename = setup_logging()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    try:
        # Find all dual vocabulary models
        models = find_dual_vocabulary_models()
        
        total_models = sum(len(approach_models) for approach_models in models.values())
        if total_models == 0:
            print("No dual vocabulary models found!")
            print("Expected model naming: best_model_{size}_{approach}.pt")
            print("Where size is '10k', '100k', or 'full' and approach is 'realistic' or 'consistent'")
            return
        
        print(f"\nFound {total_models} models to evaluate")
        
        # Evaluate all models
        all_results = {}
        
        for approach in ['realistic', 'consistent']:
            for dataset_size, model_path in models[approach].items():
                model_key = f"{dataset_size}_{approach}"
                print(f"\nEvaluating {model_key}...")
                
                try:
                    results = load_and_evaluate_model(model_path, dataset_size, approach, device)
                    all_results[model_key] = results
                except Exception as e:
                    print(f"Error evaluating {model_key}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
        
        if not all_results:
            print("No models were successfully evaluated!")
            return
        
        # Create comparison plots and summary
        print(f"\n{'='*80}")
        print("CREATING DUAL VOCABULARY COMPARISON ANALYSIS")
        print(f"{'='*80}")
        
        create_dual_vocabulary_comparison_plots(all_results, timestamp)
        summary_df = create_dual_vocabulary_summary_table(all_results, timestamp)
        
        print(f"\nDual vocabulary analysis completed!")
        print(f"Generated files:")
        print(f"• dual_vocabulary_roc_curves_{timestamp}.png")
        print(f"• dual_vocabulary_metrics_comparison_{timestamp}.png") 
        print(f"• vocabulary_coverage_analysis_{timestamp}.png")
        print(f"• dual_vocabulary_results_{timestamp}.csv")
        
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
    main() target_col='status')
    val_dataset = Dataset(val_df, col_to_stype, target_col='status')
    test_dataset = Dataset(test_df, col_to_stype, target_col='status')
    
    train_dataset.materialize()
    val_dataset.materialize()
    test_dataset.materialize()
    
    col_stats = train_dataset.col_stats
    col_names_dict = train_dataset.convert_to_tensor_frame.col_names_dict
    
else:  # approach == 'consistent'
    # Use full dataset vocabulary
    with torch.device('cpu'):
        full_dataset.materialize()
    
    full_col_stats = full_dataset.col_stats.copy()
    full_col_names_dict = full_dataset.col_names_dict.copy()
    
    train_dataset = Dataset(train_df, col_to_stype,