# evaluate_android_security.py
import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import roc_curve, auc, accuracy_score, roc_auc_score, confusion_matrix, precision_recall_curve
from tqdm import tqdm
import torch.nn.functional as F
import torch_frame
import pandas as pd

from torch_frame.data import DataLoader, Dataset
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

def setup_logging():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'evaluation_log_{timestamp}.txt'
    sys.stdout = Logger(log_filename)
    return log_filename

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

def load_dataset_with_vocab(checkpoint):
    """Load dataset using checkpoint's vocabulary."""
    print("\nLoading dataset with checkpoint vocabulary...")
    
    # Get vocabulary from checkpoint
    vocab_info = checkpoint['vocab_info']
    col_stats = vocab_info['col_stats']
    col_names_dict = vocab_info['col_names_dict']
    
    # Load the AndroidSecurity dataset to get splits and column mappings
    full_dataset = AndroidSecurity(root='data/android_security')
    with torch.device('cpu'):
        full_dataset.materialize()
    
    # Load the raw CSV data
    csv_path = 'data/android_security/corrected_permacts.csv'
    df = pd.read_csv(csv_path, usecols=SELECTED_FEATURES + ['status'])
    df.index = np.arange(len(df))
    
    # Create validation and test splits using the same indices
    val_indices = full_dataset.val_indices
    test_indices = full_dataset.test_indices
    
    val_df = df.loc[val_indices].copy().dropna()
    test_df = df.loc[test_indices].copy().dropna()
    
    # Get column type mappings
    col_to_stype = full_dataset.col_to_stype
    
    # Create datasets with the EXACT same col_stats from training
    val_dataset = DatasetWithCustomStats(val_df, col_to_stype, target_col='status', custom_col_stats=col_stats)
    test_dataset = DatasetWithCustomStats(test_df, col_to_stype, target_col='status', custom_col_stats=col_stats)
    
    # Materialize with the saved vocabularies
    val_dataset.materialize()
    test_dataset.materialize()
    
    print(f"Loaded {len(val_dataset)} validation and {len(test_dataset)} test samples")
    
    return val_dataset, test_dataset

def load_best_model(checkpoint_dir):
    """Load the best model with correct categorical dimensions."""
    # Find the most recent run directory
    run_dirs = [d for d in os.listdir(checkpoint_dir) if d.startswith('run_')]
    if not run_dirs:
        raise FileNotFoundError("No run directories found")
    latest_run = max(run_dirs)
    
    # Load the best model from that run
    model_path = os.path.join(checkpoint_dir, latest_run, 'best_model.pt')
    print(f"\nLoading model from: {model_path}")
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # Debug information about the checkpoint
        print("\nCheckpoint contents:")
        for key in checkpoint.keys():
            if isinstance(checkpoint[key], dict):
                print(f"{key}: {len(checkpoint[key])} items")
            else:
                print(f"{key}: {type(checkpoint[key])}")
        
        # Print model architecture parameters
        print("\nModel architecture:")
        for key, value in checkpoint['args'].items():
            print(f"{key}: {value}")
        
        return checkpoint
        
    except Exception as e:
        print(f"\nError loading checkpoint: {e}")
        print(f"Checkpoint path: {model_path}")
        raise

@torch.no_grad()
def evaluate_model_on_dataset(model, dataset, device, batch_size=512):
    """Evaluate model and return metrics with batching to avoid OOM."""
    
    model.eval()
    tensor_frame = dataset.tensor_frame
    
    # Get total number of samples
    total_samples = tensor_frame.y.size(0)
    all_probs = []
    
    # Process in batches to avoid OOM
    for start_idx in range(0, total_samples, batch_size):
        end_idx = min(start_idx + batch_size, total_samples)
        
        # Create batch tensor frame
        batch_tensor_frame = tensor_frame[start_idx:end_idx]
        
        # Forward pass
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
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
        'recall': recall,
        'y_true': y_true,
        'y_pred': probs
    }

@torch.no_grad()
def evaluate_and_plot(model, val_dataset, test_dataset, device):
    """Evaluate model and create plots."""
    print("\nEvaluating model...")
    
    print("\nDataset sizes:")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Evaluate on both datasets
    print("Evaluating validation set...")
    val_results = evaluate_model_on_dataset(model, val_dataset, device)
    
    print("Evaluating test set...")
    test_results = evaluate_model_on_dataset(model, test_dataset, device)
    
    # Print results
    print(f"\nValidation Set Results:")
    print(f"Accuracy: {val_results['accuracy']:.4f}")
    print(f"ROC AUC: {val_results['roc_auc']:.4f}")
    print(f"PR AUC: {val_results['pr_auc']:.4f}")
    
    print(f"\nTest Set Results:")
    print(f"Accuracy: {test_results['accuracy']:.4f}")
    print(f"ROC AUC: {test_results['roc_auc']:.4f}")
    print(f"PR AUC: {test_results['pr_auc']:.4f}")
    
    # Additional metrics for test set
    tn, fp, fn, tp = confusion_matrix(test_results['y_true'], test_results['y_pred'] > 0.5).ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * (precision * recall) / (precision + recall)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Plot ROC curves
    plt.figure(figsize=(10, 8))
    
    plt.plot(val_results['fpr'], val_results['tpr'], 
             label=f'Validation (AUC = {val_results["roc_auc"]:.3f})', linewidth=2)
    plt.plot(test_results['fpr'], test_results['tpr'], 
             label=f'Test (AUC = {test_results["roc_auc"]:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    # Save plot
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plt.savefig(f'trompt_evaluation_roc_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return val_results, test_results

def analyze_dataset_splits(val_dataset, test_dataset):
    """Analyze the characteristics of dataset splits."""
    print("\n=== Dataset Split Analysis ===")
    
    # Class distribution
    val_labels = val_dataset.tensor_frame.y.cpu().numpy()
    test_labels = test_dataset.tensor_frame.y.cpu().numpy()
    
    print("\nClass Distribution:")
    print(f"Validation set (n={len(val_labels)}):")
    val_counts = np.bincount(val_labels.astype(int))
    print(f"- Class 0 (Benign): {val_counts[0]} ({val_counts[0]/len(val_labels)*100:.1f}%)")
    print(f"- Class 1 (Malicious): {val_counts[1]} ({val_counts[1]/len(val_labels)*100:.1f}%)")
    
    print(f"\nTest set (n={len(test_labels)}):")
    test_counts = np.bincount(test_labels.astype(int))
    print(f"- Class 0 (Benign): {test_counts[0]} ({test_counts[0]/len(test_labels)*100:.1f}%)")
    print(f"- Class 1 (Malicious): {test_counts[1]} ({test_counts[1]/len(test_labels)*100:.1f}%)")

def main():
    log_filename = setup_logging()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        # Load checkpoint first
        checkpoint = load_best_model('./checkpoints')
        
        if 'vocab_info' not in checkpoint:
            raise ValueError("Checkpoint doesn't contain vocabulary info - need to retrain with updated script!")
        
        # Load dataset with checkpoint's vocabulary
        val_dataset, test_dataset = load_dataset_with_vocab(checkpoint)
        
        # Extract vocabulary info
        vocab_info = checkpoint['vocab_info']
        
        # Create model with EXACT same configuration and vocabulary
        model = Trompt(
            channels=checkpoint['args']['channels'],
            out_channels=2,
            num_prompts=checkpoint['args']['num_prompts'],
            num_layers=checkpoint['args']['num_layers'],
            col_stats=vocab_info['col_stats'],
            col_names_dict=vocab_info['col_names_dict'],
        ).to(device)
        
        # Load model weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Model loaded successfully!")
        print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
        
        # Analyze dataset splits
        analyze_dataset_splits(val_dataset, test_dataset)
        
        # Evaluate model
        val_results, test_results = evaluate_and_plot(model, val_dataset, test_dataset, device)
        
        # Compare with checkpoint accuracies
        print(f"\n=== Checkpoint vs Evaluation Comparison ===")
        print(f"Checkpoint validation accuracy: {checkpoint.get('val_acc', 'N/A')}")
        print(f"Evaluated validation accuracy: {val_results['accuracy']:.4f}")
        print(f"Checkpoint test accuracy: {checkpoint.get('test_acc', 'N/A')}")
        print(f"Evaluated test accuracy: {test_results['accuracy']:.4f}")
        
        if 'val_acc' in checkpoint:
            val_match = "✓" if abs(checkpoint['val_acc'] - val_results['accuracy']) < 0.001 else "✗"
            test_match = "✓" if abs(checkpoint['test_acc'] - test_results['accuracy']) < 0.001 else "✗"
            print(f"Validation accuracy match: {val_match}")
            print(f"Test accuracy match: {test_match}")
        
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