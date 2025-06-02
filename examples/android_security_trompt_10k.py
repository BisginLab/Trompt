"""Training script for Trompt model on Android security dataset (10k samples)."""
import argparse
import os
import os.path as osp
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
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import torch_frame
from torch_frame.data import DataLoader
from torch_frame.datasets import AndroidSecurity
from torch_frame.nn import Trompt
from torch_frame.data import Dataset
from sklearn.metrics import roc_auc_score, accuracy_score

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

# Define categorical features
CATEGORICAL_FEATURES = [
    'ContentRating', 'Genre', 'CurrentVersion', 'AndroidVersion',
    'DeveloperCategory', 'lowest_android_version', 'highest_android_version'
]

class TeeLogger:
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

def setup_logging(args):
    # Create logging directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = osp.join(args.checkpoint_dir, f'run_{timestamp}')
    os.makedirs(log_dir, exist_ok=True)
    
    # Setup console logging
    log_file = osp.join(log_dir, 'training.log')
    sys.stdout = TeeLogger(log_file)
    
    # Setup CSV logging
    csv_file = osp.join(log_dir, 'metrics.csv')
    csv_logger = csv.writer(open(csv_file, 'w'))
    csv_logger.writerow(['epoch', 'learning_rate', 'train_loss', 'train_acc', 'val_acc', 'test_acc'])
    
    return log_dir, csv_logger

def print_memory_stats():
    if torch.cuda.is_available():
        print(f"\nGPU Memory Usage:")
        print(f"- Allocated: {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MB")
        print(f"- Cached: {torch.cuda.memory_reserved() / 1024 / 1024:.2f} MB")
        print(f"- Max Allocated: {torch.cuda.max_memory_allocated() / 1024 / 1024:.2f} MB")

# Set CUDA environment variables before any CUDA operations
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = '1'  # Enable device-side assertions

# Use TF32 for faster matrix multiplication
torch.set_float32_matmul_precision('high')

# CUDA debugging setup
if torch.cuda.is_available():
    try:
        # Initialize CUDA before any other CUDA operations
        torch.cuda.init()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        print("\nCUDA Configuration:")
        print(f"Device: {torch.cuda.get_device_name()}")
        print(f"Device capability: {torch.cuda.get_device_capability()}")
        print(f"Memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"Memory cached: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"PyTorch CUDA build version: {torch._C._cuda_getCompiledVersion()}")
    except RuntimeError as e:
        print(f"CUDA initialization error: {e}")
        print("Falling back to CPU...")
        os.environ['CUDA_VISIBLE_DEVICES'] = ''

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def main():
    parser = argparse.ArgumentParser(description='Train Trompt model on Android Security dataset (10k samples)')
    parser.add_argument('--data_dir', type=str, default='data/android_security', help='Directory containing the dataset')
    parser.add_argument('--indices_dir', type=str, default='indices', help='Directory containing the indices files')
    parser.add_argument('--channels', type=int, default=48, help='Number of channels in Trompt')
    parser.add_argument('--num_prompts', type=int, default=48, help='Number of prompts in Trompt')
    parser.add_argument('--num_layers', type=int, default=8, help='Number of layers in Trompt')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    parser.add_argument('--weight_decay', type=float, default=2e-3, help='Weight decay')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=20, help='Patience for early stopping')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--compile', action='store_true', help='Use torch.compile()')
    parser.add_argument('--max_grad_norm', type=float, default=0.5, help='Maximum gradient norm')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Number of warmup epochs')
    parser.add_argument('--label_smoothing', type=float, default=0.2, help='Label smoothing factor')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--mixup_alpha', type=float, default=0.2, help='Mixup alpha parameter')
    parser.add_argument('--dropout', type=float, default=0.6, help='Dropout rate')
    
    args = parser.parse_args()
    
    # Set up logging with new format
    log_dir, csv_logger = setup_logging(args)
    
    # Save command line arguments
    with open(osp.join(log_dir, 'args.txt'), 'w') as f:
        for arg, value in vars(args).items():
            f.write(f'{arg}: {value}\n')
    
    print("\nTraining configuration:")
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print(f"Log directory: {log_dir}")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    
    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Load indices for 10k samples first
    print("\nLoading indices for 10k samples...")
    train_indices = np.load(os.path.join(args.indices_dir, 'train_indices_10000.npy'))
    val_indices = np.load(os.path.join(args.indices_dir, 'val_indices_10000.npy'))
    test_indices = np.load(os.path.join(args.indices_dir, 'test_indices_10000.npy'))
    
    print(f"Loaded indices:")
    print(f"Train: {len(train_indices)} samples")
    print(f"Val: {len(val_indices)} samples")
    print(f"Test: {len(test_indices)} samples")
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    csv_path = os.path.join(args.data_dir, 'corrected_permacts.csv')
    df = pd.read_csv(csv_path, usecols=SELECTED_FEATURES + ['status'])

    # Ensure DataFrame index matches the original row indices (label-based)
    df.index = np.arange(len(df))

    # Apply indices using .loc to use label-based indices
    train_df = df.loc[train_indices].copy()
    val_df = df.loc[val_indices].copy()
    test_df = df.loc[test_indices].copy()
    
    # Now drop NaNs from each split
    train_df = train_df.dropna()
    val_df = val_df.dropna()
    test_df = test_df.dropna()
    
    print("\nSplit sizes after dropping NaNs:")
    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Test: {len(test_df)} samples")
    
    # Create dataset object with the full data (needed for stats)
    dataset = AndroidSecurity(root=args.data_dir)
    
    # Materialize dataset
    print("\nMaterializing dataset...")
    with torch.device('cpu'):
        dataset.materialize(path=osp.join(args.data_dir, 'materialized_data.pt'))
    
    # Create split datasets using our preprocessed DataFrames
    print("\nCreating split datasets...")
    train_dataset = Dataset(
        train_df, 
        dataset.col_to_stype, 
        target_col='status'
    )
    val_dataset = Dataset(
        val_df, 
        dataset.col_to_stype, 
        target_col='status'
    )
    test_dataset = Dataset(
        test_df, 
        dataset.col_to_stype, 
        target_col='status'
    )
    
    # Materialize split datasets
    print("\nMaterializing split datasets...")
    train_dataset.materialize()
    val_dataset.materialize()
    test_dataset.materialize()
    
    # Debug prints for dataset attributes
    print("\nDebug: Main dataset attributes:")
    print(f"col_names_dict: {dataset.col_names_dict}")
    print(f"col_stats keys: {dataset.col_stats.keys()}")
    
    print("\nDebug: Train dataset attributes:")
    print(f"col_names_dict: {train_dataset.convert_to_tensor_frame.col_names_dict}")
    print(f"col_stats keys: {train_dataset.col_stats.keys()}")
    
    # Create data loaders using torch_frame's DataLoader
    train_loader = DataLoader(
        train_dataset.tensor_frame,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for exact comparison
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset.tensor_frame,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 for exact comparison
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset.tensor_frame,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 for exact comparison
        pin_memory=True
    )
    
    # Initialize model
    model = Trompt(
        channels=args.channels,
        num_prompts=args.num_prompts,
        num_layers=args.num_layers,
        out_channels=2,
        col_stats=train_dataset.col_stats,
        col_names_dict=train_dataset.convert_to_tensor_frame.col_names_dict
    )
    
    if args.compile:
        model = torch.compile(model)
    
    # Move model to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"\n[DEBUG] Model device: {next(model.parameters()).device}")
    print(f"[DEBUG] Using device: {device}")
    if torch.cuda.is_available():
        print(f"[DEBUG] CUDA device count: {torch.cuda.device_count()}")
        print(f"[DEBUG] Current CUDA device: {torch.cuda.current_device()}")
        print(f"[DEBUG] CUDA device name: {torch.cuda.get_device_name(device)}")
        print(f"[DEBUG] CUDA memory allocated: {torch.cuda.memory_allocated(device) / 1024 / 1024:.2f} MB")
        print(f"[DEBUG] CUDA memory reserved: {torch.cuda.memory_reserved(device) / 1024 / 1024:.2f} MB")
    
    # Initialize optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        verbose=True,
        min_lr=args.min_lr
    )
    
    # Initialize loss function with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # Training loop
    best_val_acc = 0
    patience_counter = 0
    best_epoch = 0
    
    for epoch in range(args.epochs):
        print(f"\n[DEBUG] Starting epoch {epoch+1} on device: {device}")
        if torch.cuda.is_available():
            print(f"[DEBUG] CUDA memory allocated: {torch.cuda.memory_allocated(device) / 1024 / 1024:.2f} MB at epoch start")
        # Learning rate warmup
        if epoch < args.warmup_epochs:
            lr_scale = min(1., float(epoch + 1) / float(args.warmup_epochs))
            for pg in optimizer.param_groups:
                pg['lr'] = lr_scale * args.lr
        
        # Training
        model.train()
        train_loss = 0
        train_preds = []
        train_labels = []
        
        for i, tf in enumerate(train_loader):
            tf = tf.to(device)
            if i == 0:
                print(f"[DEBUG] Batch 0 tf.y device: {tf.y.device}")
                print(f"[DEBUG] Batch 0 model param device: {next(model.parameters()).device}")
            
            # Mixup augmentation
            if args.mixup_alpha > 0:
                lam = np.random.beta(args.mixup_alpha, args.mixup_alpha)
                batch_size = tf.y.size(0)
                index = torch.randperm(batch_size).to(device)
                mixed_tf = mixup_batch(tf, alpha=args.mixup_alpha)
                
                # Forward pass
                logits = model(mixed_tf)
                logits = logits.mean(dim=1)
                probs = torch.softmax(logits, dim=1)
                
                # Calculate loss for mixup
                loss = lam * criterion(logits, mixed_tf.y) + (1 - lam) * criterion(logits, mixed_tf.mixed_y)
                
                train_preds.extend(probs[:, 1].cpu().detach().numpy())
                train_labels.extend(tf.y.cpu().numpy())
            else:
                logits = model(tf)
                logits = logits.mean(dim=1)
                probs = torch.softmax(logits, dim=1)
                loss = criterion(logits, tf.y)
                
                train_preds.extend(probs[:, 1].cpu().detach().numpy())
                train_labels.extend(tf.y.cpu().numpy())
            
            # Gradient accumulation
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            
            if (i + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_acc = evaluate(model, train_loader, device, "Train")
        
        # Validation
        model.eval()
        val_loss = 0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for tf in val_loader:
                tf = tf.to(device)
                logits = model(tf)
                logits = logits.mean(dim=1)
                probs = torch.softmax(logits, dim=1)
                val_loss += criterion(logits, tf.y).item()
                val_preds.extend(probs[:, 1].cpu().numpy())
                val_labels.extend(tf.y.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_acc = evaluate(model, val_loader, device, "Val")
        
        # Update learning rate based on validation accuracy
        scheduler.step(val_acc)
        
        # Log metrics
        print(f"Epoch {epoch+1:3d} - "
              f"LR: {get_lr(optimizer):.2e}, "
              f"Train Loss: {train_loss:.4f}, "
              f"Train Acc: {train_acc:.4f}, "
              f"Val Acc: {val_acc:.4f}")
        
        # Log to CSV in the same format
        csv_logger.writerow([
            epoch + 1,
            get_lr(optimizer),
            train_loss,
            train_acc,
            val_acc,
            test_acc if 'test_acc' in locals() else 0.0
        ])
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_epoch = epoch + 1
            # Save best model
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, os.path.join(log_dir, 'best_model_10k.pt'))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping triggered! No improvement for {args.patience} epochs.")
                print(f"Best validation accuracy was {best_val_acc:.4f} at epoch {best_epoch}")
                break
    
    # Test best model
    torch.serialization.add_safe_globals(['numpy._core.multiarray.scalar'])
    checkpoint = torch.load(os.path.join(log_dir, 'best_model_10k.pt'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_loss = 0
    test_preds = []
    test_labels = []
    
    with torch.no_grad():
        for tf in test_loader:
            tf = tf.to(device)
            logits = model(tf)
            # Average over layers and take softmax
            logits = logits.mean(dim=1)
            probs = torch.softmax(logits, dim=1)
            # Extract positive class probability
            test_preds.extend(probs[:, 1].cpu().numpy())
            test_labels.extend(tf.y.cpu().numpy())
    
    test_loss /= len(test_loader)
    test_acc = evaluate(model, test_loader, device, "Test")
    
    logging.info(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
    
    # Save final results
    results = {
        'test_acc': test_acc,
        'test_loss': test_loss,
        'epochs_trained': epoch + 1
    }
    
    np.save(os.path.join(log_dir, 'results_10k.npy'), results)

    print(f"\nFinal Results:")
    print(f"Best Val Acc: {best_val_acc:.4f}")
    print(f"Best Test Acc: {test_acc:.4f}")
    print(f"Best model saved to: {os.path.join(log_dir, 'best_model_10k.pt')}")
    print(f"Training log saved to: {log_dir}")

def mixup_batch(tf, alpha=0.2):
    """Apply mixup augmentation to a batch."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = len(tf.y)
    index = torch.randperm(batch_size, device=tf.y.device)
    
    # Mix the features
    mixed_features = {}
    for key, value in tf.feat_dict.items():
        mixed_features[key] = lam * value + (1 - lam) * value[index]
    
    # Create new tensor frame with mixed features
    mixed_tf = tf.__class__(mixed_features, tf.col_names_dict)
    mixed_tf.y = tf.y  # Original labels
    mixed_tf.mixed_y = tf.y[index]  # Mixed labels
    mixed_tf.lam = lam
    
    return mixed_tf

def evaluate(model, loader, device, desc="Eval"):
    model.eval()
    correct = 0
    total = 0
    for tf in tqdm(loader, desc=desc):
        tf = tf.to(device)
        logits = model(tf)
        logits = logits.mean(dim=1)
        pred = logits.argmax(dim=-1)
        correct += (pred == tf.y).sum().item()
        total += len(tf.y)
    return correct / total

if __name__ == '__main__':
    main() 