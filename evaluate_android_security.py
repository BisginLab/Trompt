import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import roc_curve, auc, accuracy_score
from tqdm import tqdm
import torch.nn.functional as F
import torch_frame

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
    log_filename = f'evaluation_log_{timestamp}.txt'
    sys.stdout = Logger(log_filename)
    return log_filename

def load_dataset():
    print("Loading dataset...")
    # Use the current working directory instead of relative path
    path = os.path.join(os.getcwd(), "data", "android_security")
    print(f"Looking for dataset in: {path}")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset directory not found at: {path}")
    
    csv_path = os.path.join(path, 'corrected_permacts.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")
    
    dataset = AndroidSecurity(root=path)
    
    # Materialize on CPU
    with torch.device('cpu'):
        dataset.materialize(path=os.path.join(path, 'materialized_data.pt'))
    
    # Split dataset
    _, val_dataset, test_dataset = dataset[:0.7], dataset[0.7:0.85], dataset[0.85:]
    
    return val_dataset, test_dataset

def load_best_model(checkpoint_dir):
    # Find the most recent run directory
    run_dirs = [d for d in os.listdir(checkpoint_dir) if d.startswith('run_')]
    if not run_dirs:
        raise FileNotFoundError("No run directories found")
    latest_run = max(run_dirs)
    
    # Load the best model from that run
    model_path = os.path.join(checkpoint_dir, latest_run, 'best_model.pt')
    print(f"\nLoading model from: {model_path}")
    
    checkpoint = torch.load(model_path)
    
    # Debug information
    print("\nModel state dict keys:")
    state_dict = checkpoint['model_state_dict']
    for key in state_dict.keys():
        if not key.startswith('_orig_mod'):
            print(f"Original key: {key}")
    
    # Remove '_orig_mod.' prefix from state dict keys if present
    if all(k.startswith('_orig_mod.') for k in state_dict.keys()):
        print("\nRemoving '_orig_mod.' prefix from state dict keys")
        new_state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        checkpoint['model_state_dict'] = new_state_dict
    
    print("\nSaved Metrics from Training:")
    print(f"Best validation accuracy: {checkpoint['val_acc']:.4f}")
    print(f"Best test accuracy: {checkpoint['test_acc']:.4f}")
    
    return checkpoint

@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    
    for tf in tqdm(loader, desc="Getting predictions"):
        tf = tf.to(device)
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            out = model(tf)
            # Average predictions across layers
            probs = torch.softmax(out, dim=-1).mean(dim=1)
            all_probs.append(probs[:, 1].cpu())  # Keep only positive class probability
            all_labels.append(tf.y.cpu())
    
    return torch.cat(all_probs), torch.cat(all_labels)

def evaluate_and_plot(model, val_loader, test_loader, device):
    """Evaluate model and plot ROC curves."""
    model.eval()
    results = {}
    
    for name, loader in [("Validation", val_loader), ("Test", test_loader)]:
        y_true = []
        y_pred = []
        
        with torch.no_grad():
            for tf in loader:
                tf = tf.to(device)
                out = model(tf)
                # Only use final layer predictions (last prediction for each sample)
                final_layer_preds = out.view(-1, model.num_layers, 2)[:, -1, :]
                y_true.append(tf.y)
                y_pred.append(F.softmax(final_layer_preds, dim=-1)[:, 1])
        
        y_true = torch.cat(y_true).cpu().numpy()
        y_pred = torch.cat(y_pred).cpu().numpy()
        
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)
        results[name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}
        
        print(f"\n{name} Set Results:")
        print(f"ROC AUC: {roc_auc:.4f}")
        
        # Calculate accuracy
        acc = accuracy_score(y_true, y_pred > 0.5)
        print(f"Accuracy: {acc:.4f}")
    
    # Plot ROC curves
    plt.figure(figsize=(10, 8))
    for name, metrics in results.items():
        plt.plot(metrics["fpr"], metrics["tpr"], label=f'{name} (AUC = {metrics["auc"]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    
    # Save plot
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plt.savefig(f'trompt_roc_curve_{timestamp}.png')
    plt.close()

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

def analyze_feature_distributions(val_dataset, test_dataset):
    """Analyze feature distributions across splits."""
    print("\n=== Feature Distribution Analysis ===")
    
    val_frame = val_dataset.tensor_frame
    test_frame = test_dataset.tensor_frame
    
    # Analyze numerical features
    print("\nNumerical Feature Statistics:")
    for stype, features in val_frame.feat_dict.items():
        if isinstance(features, dict):  # Skip nested structures
            continue
            
        print(f"\nFeature type: {stype}")
        if stype == torch_frame.categorical:
            # For categorical features, show unique value counts
            val_unique = features.unique()
            test_unique = test_frame.feat_dict[stype].unique()
            print(f"Validation set: {len(val_unique)} unique values, range [{features.min().item()}, {features.max().item()}]")
            print(f"Test set: {len(test_unique)} unique values, range [{test_frame.feat_dict[stype].min().item()}, {test_frame.feat_dict[stype].max().item()}]")
        else:
            # For numerical features, show standard statistics
            val_stats = torch.tensor([
                features.float().mean().item(),
                features.float().std().item(),
                features.float().min().item(),
                features.float().max().item()
            ])
            
            test_stats = torch.tensor([
                test_frame.feat_dict[stype].float().mean().item(),
                test_frame.feat_dict[stype].float().std().item(),
                test_frame.feat_dict[stype].float().min().item(),
                test_frame.feat_dict[stype].float().max().item()
            ])
            
            print("Validation set: mean={:.3f}, std={:.3f}, min={:.3f}, max={:.3f}".format(*val_stats))
            print("Test set: mean={:.3f}, std={:.3f}, min={:.3f}, max={:.3f}".format(*test_stats))
            print(f"Max difference: {torch.abs(val_stats - test_stats).max().item():.3f}")

@torch.no_grad()
def analyze_model_confidence(model, loader, device, split_name):
    """Analyze model's prediction confidence."""
    model.eval()
    confidences = []
    correct_confidences = []
    incorrect_confidences = []
    
    for tf in tqdm(loader, desc=f"Analyzing {split_name} predictions"):
        tf = tf.to(device)
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            out = model(tf)
            probs = torch.softmax(out, dim=-1).mean(dim=1)
            confidence, preds = torch.max(probs, dim=1)
            
            # Store confidences
            confidences.extend(confidence.cpu().numpy())
            
            # Separate correct and incorrect predictions
            correct = (preds == tf.y)
            correct_confidences.extend(confidence[correct].cpu().numpy())
            incorrect_confidences.extend(confidence[~correct].cpu().numpy())
    
    print(f"\n=== Model Confidence Analysis ({split_name}) ===")
    print(f"Average confidence: {np.mean(confidences):.3f}")
    print(f"Correct predictions confidence: {np.mean(correct_confidences):.3f}")
    print(f"Incorrect predictions confidence: {np.mean(incorrect_confidences):.3f}")
    
    # Plot confidence distribution
    plt.figure(figsize=(10, 6))
    plt.hist(correct_confidences, bins=50, alpha=0.5, label='Correct', density=True)
    plt.hist(incorrect_confidences, bins=50, alpha=0.5, label='Incorrect', density=True)
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Density')
    plt.title(f'Model Confidence Distribution ({split_name})')
    plt.legend()
    plt.savefig(f'confidence_dist_{split_name.lower()}.png')
    plt.close()

def main():
    # Setup logging
    log_filename = setup_logging()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        # Load dataset and model
        val_dataset, test_dataset = load_dataset()
        
        # Analyze datasets
        analyze_dataset_splits(val_dataset, test_dataset)
        analyze_feature_distributions(val_dataset, test_dataset)
        
        # Create data loaders
        loader_kwargs = {
            'batch_size': 32,
            'pin_memory': True,
            'num_workers': 0,
            'persistent_workers': False,
        }
        
        val_loader = DataLoader(val_dataset.tensor_frame, **loader_kwargs)
        test_loader = DataLoader(test_dataset.tensor_frame, **loader_kwargs)
        
        # Load and initialize model
        checkpoint = load_best_model('./checkpoints')
        model = Trompt(
            channels=checkpoint['args']['channels'],
            out_channels=2,
            num_prompts=checkpoint['args']['num_prompts'],
            num_layers=checkpoint['args']['num_layers'],
            col_stats=val_dataset.col_stats,
            col_names_dict=val_dataset.tensor_frame.col_names_dict,
        ).to(device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Analyze model behavior
        analyze_model_confidence(model, val_loader, device, "Validation")
        analyze_model_confidence(model, test_loader, device, "Test")
        
        # Regular evaluation
        evaluate_and_plot(model, val_loader, test_loader, device)
        
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        raise
    finally:
        # Restore normal stdout
        sys.stdout = sys.stdout.terminal
        print(f"Evaluation log saved to: {log_filename}")

if __name__ == "__main__":
    main()
