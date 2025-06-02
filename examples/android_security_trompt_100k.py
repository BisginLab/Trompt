"""Training script for Trompt model on Android security dataset (100k samples) - Fair Comparison Version."""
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
    process = psutil.Process()
    ram_used = process.memory_info().rss / 1024 / 1024
    ram_percent = process.memory_percent()
    system_total = psutil.virtual_memory().total / 1024 / 1024
    system_available = psutil.virtual_memory().available / 1024 / 1024
    
    print(f"\nSystem Memory Usage:")
    print(f"- Total RAM: {system_total:.2f} MB")
    print(f"- Available RAM: {system_available:.2f} MB")
    print(f"- Process RAM Used: {ram_used:.2f} MB ({ram_percent:.1f}%)")
    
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
    parser = argparse.ArgumentParser(description='Train Trompt model on Android Security dataset (100k samples)')
    parser.add_argument('--data_dir', type=str, default='data/android_security', help='Directory containing the dataset')
    parser.add_argument('--indices_dir', type=str, default='indices', help='Directory containing the indices files')
    # Scale up model size for 100k samples (between 10k and full dataset)
    parser.add_argument('--channels', type=int, default=72, help='Number of channels in Trompt')
    parser.add_argument('--num_prompts', type=int, default=72, help='Number of prompts in Trompt')
    parser.add_argument('--num_layers', type=int, default=8, help='Number of layers in Trompt')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    # Scale up learning rate for 100k samples (between 10k and full dataset)
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    # Scale weight decay for 100k samples
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='Weight decay')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=20, help='Patience for early stopping')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--compile', action='store_true', help='Use torch.compile()')
    parser.add_argument('--max_grad_norm', type=float, default=0.5, help='Maximum gradient norm')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--warmup_epochs', type=int, default=10, help='Number of warmup epochs')
    parser.add_argument('--label_smoothing', type=float, default=0.2, help='Label smoothing factor')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--mixup_alpha', type=float, default=0.3, help='Mixup alpha parameter')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint')
    
    args = parser.parse_args()
    
    # Set memory-related flags
    torch.backends.cuda.max_split_size_mb = 512  # Limit CUDA memory splits
    torch.backends.cudnn.benchmark = True  # Enable cudnn autotuner
    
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load indices for 100k samples
    print("\nLoading indices for 100k samples...")
    train_indices = np.load(os.path.join(args.indices_dir, 'train_indices_100000.npy'))
    val_indices = np.load(os.path.join(args.indices_dir, 'val_indices_100000.npy'))
    test_indices = np.load(os.path.join(args.indices_dir, 'test_indices_100000.npy'))
    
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
    
    # Force garbage collection before dataset operations
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    # Create dataset object with the full data (needed for stats)
    dataset = AndroidSecurity(root=args.data_dir)
    
    print("\nMemory before materialization:")
    print_memory_stats()
    
    # Materialize dataset on CPU
    print("\nMaterializing dataset...")
    try:
        with torch.device('cpu'):
            dataset.materialize(path=osp.join(args.data_dir, 'materialized_data.pt'))
        print("\nMemory after materializing dataset:")
        print_memory_stats()
    except RuntimeError as e:
        print(f"\nError during dataset materialization: {e}")
        print("\nCurrent memory state:")
        print_memory_stats()
        raise
    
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
    
    # Clean up memory after materialization
    gc.collect()
    torch.cuda.empty_cache()
    
    # Debug prints for dataset attributes
    print("\nDebug: Main dataset attributes:")
    print(f"col_names_dict: {dataset.col_names_dict}")
    print(f"col_stats keys: {dataset.col_stats.keys()}")
    
    print("\nDebug: Train dataset attributes:")
    print(f"col_names_dict: {train_dataset.convert_to_tensor_frame.col_names_dict}")
    print(f"col_stats keys: {train_dataset.col_stats.keys()}")
    
    # Create data loaders with memory optimization
    print("\nPreparing data loaders...")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # Data loader settings
    loader_kwargs = {
        'batch_size': args.batch_size,
        'pin_memory': True,
        'num_workers': 0,  # Keep at 0 for debugging
        'persistent_workers': False,  # Must be False when num_workers=0
    }

    train_loader = DataLoader(
        train_dataset.tensor_frame,
        shuffle=True,
        drop_last=True,
        **loader_kwargs
    )
    
    eval_loader_kwargs = {
        **loader_kwargs,
        'batch_size': args.batch_size * 2,
    }
    
    val_loader = DataLoader(
        val_dataset.tensor_frame,
        **eval_loader_kwargs
    )
    
    test_loader = DataLoader(
        test_dataset.tensor_frame,
        **eval_loader_kwargs
    )
    
    # Initialize model with memory optimization
    print("\nInitializing model...")
    model = Trompt(
        channels=args.channels,
        num_prompts=args.num_prompts,
        num_layers=args.num_layers,
        out_channels=2,
        col_stats=train_dataset.col_stats,
        col_names_dict=train_dataset.convert_to_tensor_frame.col_names_dict
    )
    
    if args.compile:
        try:
            print("\nCompiling model...")
            model = torch.compile(model)
            print("Model successfully compiled")
        except Exception as e:
            print(f"Error during model compilation: {e}")
            print("Continuing without compilation...")
    
    # Move model to GPU with error checking
    if torch.cuda.is_available():
        try:
            print("Moving model to GPU...")
            model = model.to(device)
            torch.cuda.synchronize()  # Ensure model is moved to GPU
            print("Model successfully moved to GPU")
        except RuntimeError as e:
            print(f"\nError moving model to GPU: {e}")
            print("\nCurrent GPU state:")
            print_memory_stats()
            raise
    
    print(f"\n[DEBUG] Model device: {next(model.parameters()).device}")
    print(f"[DEBUG] Using device: {device}")
    if torch.cuda.is_available():
        print(f"[DEBUG] CUDA device count: {torch.cuda.device_count()}")
        print(f"[DEBUG] Current CUDA device: {torch.cuda.current_device()}")
        print(f"[DEBUG] CUDA device name: {torch.cuda.get_device_name(device)}")
        print(f"[DEBUG] CUDA memory allocated: {torch.cuda.memory_allocated(device) / 1024 / 1024:.2f} MB")
        print(f"[DEBUG] CUDA memory reserved: {torch.cuda.memory_reserved(device) / 1024 / 1024:.2f} MB")
    
    # Use mixed precision training
    scaler = torch.cuda.amp.GradScaler()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Use CosineAnnealingWarmRestarts - scale T_0 for 100k samples
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=12,  # Medium restart cycle for 100k samples (between 10k T_0=10 and full T_0=15)
        T_mult=2,  # Double the cycle length after each restart
        eta_min=args.min_lr  # Minimum learning rate
    )
    
    # Initialize loss function with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # Resume from checkpoint if requested
    start_epoch = 1
    best_val_acc = 0
    best_test_acc = 0
    patience_counter = 0
    best_epoch = 0

    checkpoint_path = osp.join(log_dir, "latest_checkpoint.pt")
    best_model_path = osp.join(log_dir, "best_model_100k.pt")

    if args.resume and osp.exists(checkpoint_path):
        print(f"\nResuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint['best_val_acc']
        best_test_acc = checkpoint['best_test_acc']
        best_epoch = checkpoint['best_epoch']
        patience_counter = checkpoint['patience_counter']
        print(f"Resuming from epoch {start_epoch} with best val acc: {best_val_acc:.4f}")
    
    # Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n[DEBUG] Starting epoch {epoch} on device: {device}")
        if torch.cuda.is_available():
            print(f"[DEBUG] CUDA memory allocated: {torch.cuda.memory_allocated(device) / 1024 / 1024:.2f} MB at epoch start")
        
        # Training
        model.train()
        total_loss = 0
        optimizer.zero_grad(set_to_none=True)
        
        for i, tf in enumerate(tqdm(train_loader, desc=f"Epoch {epoch:3d}")):
            tf = tf.to(device, non_blocking=True)
            if i == 0:
                print(f"[DEBUG] Batch 0 tf.y device: {tf.y.device}")
                print(f"[DEBUG] Batch 0 model param device: {next(model.parameters()).device}")
            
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
            
            # Add explicit memory cleanup
            if i % 10 == 0:  # Every 10 batches
                torch.cuda.empty_cache()
                gc.collect()
        
        scheduler.step()
        train_loss = total_loss / len(train_loader)
        train_acc = evaluate(model, train_loader, device, "Train")
        
        # Validation
        val_acc = evaluate(model, val_loader, device, "Val")
        test_acc = best_test_acc  # Use previous best test acc unless we improve
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            test_acc = evaluate(model, test_loader, device, "Test")
            best_test_acc = test_acc
            best_epoch = epoch
            patience_counter = 0  # Reset patience counter
            
            # Save best model
            print(f"\nNew best model! Saving to {best_model_path}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': best_val_acc,
                'test_acc': best_test_acc,
                'args': vars(args),  # Save configuration with model
            }, best_model_path)
        else:
            patience_counter += 1  # Increment patience counter
        
        # Log to CSV
        csv_logger.writerow([
            epoch,
            scheduler.get_last_lr()[0],
            train_loss,
            train_acc,
            val_acc,
            test_acc
        ])
        
        # Save latest checkpoint for resuming
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_val_acc': best_val_acc,
            'best_test_acc': best_test_acc,
            'best_epoch': best_epoch,
            'patience_counter': patience_counter,
            'args': vars(args),  # Save configuration with checkpoint
        }, checkpoint_path)
        
        # Log metrics
        print(f"Epoch {epoch:3d} - "
              f"LR: {scheduler.get_last_lr()[0]:.2e}, "
              f"Train Loss: {train_loss:.4f}, "
              f"Train Acc: {train_acc:.4f}, "
              f"Val Acc: {val_acc:.4f}, "
              f"Best Test: {best_test_acc:.4f}")
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered! No improvement for {args.patience} epochs.")
            print(f"Best validation accuracy was {best_val_acc:.4f} at epoch {best_epoch}")
            break
        
        # Clear memory after epoch
        gc.collect()
        torch.cuda.empty_cache()
    
    # Test best model
    torch.serialization.add_safe_globals(['numpy._core.multiarray.scalar'])
    checkpoint = torch.load(best_model_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    final_test_acc = evaluate(model, test_loader, device, "Final Test")
    
    # Save final results
    results = {
        'test_acc': final_test_acc,
        'best_val_acc': best_val_acc,
        'best_test_acc': best_test_acc,
        'epochs_trained': epoch
    }
    
    np.save(os.path.join(log_dir, 'results_100k.npy'), results)

    print(f"\nFinal Results:")
    print(f"Best Val Acc: {best_val_acc:.4f}")
    print(f"Best Test Acc: {best_test_acc:.4f}")
    print(f"Final Test Acc: {final_test_acc:.4f}")
    print(f"Best model saved to: {best_model_path}")
    print(f"Training log saved to: {log_dir}")

@torch.no_grad()
def evaluate(model, loader, device, desc="Eval"):
    model.eval()
    correct = 0
    total = 0
    
    # Clear memory before evaluation
    gc.collect()
    torch.cuda.empty_cache()
    
    for tf in tqdm(loader, desc=desc):
        tf = tf.to(device, non_blocking=True)
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            pred = model(tf).mean(dim=1).argmax(dim=-1)
            correct += (tf.y == pred).sum().item()
            total += len(tf.y)
        
        # Clean up tensors
        del pred, tf
    
    return correct / total

if __name__ == '__main__':
    main()