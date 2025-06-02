# android_security_trompt.py
"""Training script for Trompt model on Android security dataset."""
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

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ExponentialLR
from tqdm import tqdm
import torch_frame

from torch_frame.data import DataLoader
from torch_frame.datasets import AndroidSecurity
from torch_frame.nn import Trompt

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

# Parse args (keep original Trompt values)
parser = argparse.ArgumentParser()
parser.add_argument("--channels", type=int, default=96)
parser.add_argument("--num_prompts", type=int, default=96)
parser.add_argument("--num_layers", type=int, default=8)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=0.0003)
parser.add_argument("--min_lr", type=float, default=1e-6)
parser.add_argument("--weight_decay", type=float, default=5e-4)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--patience", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--compile", action="store_true")
parser.add_argument("--max_grad_norm", type=float, default=0.5)
parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
parser.add_argument("--warmup_epochs", type=int, default=20)
parser.add_argument("--label_smoothing", type=float, default=0.2)
parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
parser.add_argument("--mixup_alpha", type=float, default=0.4)
parser.add_argument("--dropout", type=float, default=0.4)
args = parser.parse_args()

# Create checkpoint directory and setup logging
os.makedirs(args.checkpoint_dir, exist_ok=True)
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

# Set memory-related flags
torch.backends.cuda.max_split_size_mb = 512  # Limit CUDA memory splits
torch.backends.cudnn.benchmark = True  # Enable cudnn autotuner
torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
path = osp.join(osp.dirname(osp.realpath(__file__)), "..", "data", "android_security")
dataset = AndroidSecurity(root=path)
print("\nMemory before materialization:")
print_memory_stats()

# Force garbage collection before materialization
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()

try:
    # Try to materialize on CPU first
    with torch.device('cpu'):
        dataset.materialize(path=osp.join(path, 'materialized_data.pt'))
    dataset = dataset.shuffle()
    print("\nMemory after materializing dataset:")
    print_memory_stats()

    # Print dataset info
    print("\nDataset information:")
    print(f"Total samples: {len(dataset)}")
    print(f"Column names dictionary: {dataset.col_names_dict}")

    # After splitting the dataset
    print("\nUsing pre-computed stratified splits...")
    train_dataset = dataset[dataset.train_indices]
    val_dataset = dataset[dataset.val_indices]
    test_dataset = dataset[dataset.test_indices]

    # First do the analysis
    print("\nDetailed Dataset Analysis:")
    for name, split in [("Train", train_dataset), ("Val", val_dataset), ("Test", test_dataset)]:
        print(f"\n{name} Split Analysis:")
        tf = split.tensor_frame
        
        # Analyze feature distributions
        for stype, features in tf.feat_dict.items():
            print(f"\n{stype} features:")
            if str(stype) == 'categorical':
                n_unique = features.unique().numel()
                print(f"- Unique values: {n_unique}")
                print(f"- Value range: [{features.min().item()}, {features.max().item()}]")
            else:
                print(f"- Mean: {features.float().mean():.3f}")
                print(f"- Std: {features.float().std():.3f}")
        
        # Class distribution
        y = tf.y.cpu().numpy()
        print("\nClass distribution:")
        print(f"- Class 0: {(y == 0).sum()} ({(y == 0).mean()*100:.1f}%)")
        print(f"- Class 1: {(y == 1).sum()} ({(y == 1).mean()*100:.1f}%)")

    # Then create tensor frames and clean up memory
    print("\nCreating tensor frames...")
    print("Processing training split...")
    train_tensor_frame = train_dataset.tensor_frame
    del train_dataset
    gc.collect()

    print("Processing validation split...")
    val_tensor_frame = val_dataset.tensor_frame
    del val_dataset
    gc.collect()

    print("Processing test split...")
    test_tensor_frame = test_dataset.tensor_frame
    del test_dataset
    gc.collect()

    print("\nMemory after creating tensor frames:")
    print_memory_stats()

except RuntimeError as e:
    print(f"\nError during dataset processing: {e}")
    print("\nCurrent memory state:")
    print_memory_stats()
    raise

# Before creating data loaders, add explicit CUDA synchronization and error handling
try:
    print("\nPreparing data loaders...")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # Data loader settings without prefetch_factor
    loader_kwargs = {
        'batch_size': args.batch_size,
        'pin_memory': True,
        'num_workers': 0,  # Keep at 0 for debugging
        'persistent_workers': False,  # Must be False when num_workers=0
    }

    train_loader = DataLoader(
        train_tensor_frame,
        shuffle=True,
        drop_last=True,
        **loader_kwargs
    )

    eval_loader_kwargs = {
        **loader_kwargs,
        'batch_size': args.batch_size * 2,
    }

    val_loader = DataLoader(
        val_tensor_frame,
        **eval_loader_kwargs
    )

    test_loader = DataLoader(
        test_tensor_frame,
        **eval_loader_kwargs
    )

except RuntimeError as e:
    print(f"\nError during data loader creation: {e}")
    print("\nCurrent GPU state:")
    print_memory_stats()
    raise

# Model setup with memory optimization
print("\nInitializing model...")
model = Trompt(
    channels=args.channels,
    out_channels=2,
    num_prompts=args.num_prompts,
    num_layers=args.num_layers,
    col_stats=dataset.col_stats,
    col_names_dict=train_tensor_frame.col_names_dict,
)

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

if args.compile:
    try:
        print("\nCompiling model...")
        model = torch.compile(model)
        print("Model successfully compiled")
    except Exception as e:
        print(f"Error during model compilation: {e}")
        print("Continuing without compilation...")

# Use mixed precision training with memory-efficient settings
scaler = torch.cuda.amp.GradScaler()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

# Cosine annealing scheduler with warm restarts
# T_0 is the number of epochs before first restart
# T_mult is the factor by which T_i increases after each restart
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=15,  # First restart after 15 epochs
    T_mult=2,  # Double the cycle length after each restart
    eta_min=args.min_lr  # Minimum learning rate
)

# Resume from checkpoint if requested
start_epoch = 1
best_val_acc = 0
best_test_acc = 0
patience_counter = 0
best_epoch = 0

checkpoint_path = osp.join(log_dir, "latest_checkpoint.pt")
best_model_path = osp.join(log_dir, "best_model.pt")

if args.resume and osp.exists(checkpoint_path):
    print(f"\nResuming from checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path)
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

# Implement mixup augmentation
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

# Modify training loop
def train_epoch(epoch, model, train_loader, optimizer, scheduler, scaler, args):
    model.train()
    total_loss = 0
    optimizer.zero_grad(set_to_none=True)
    
    for i, tf in enumerate(tqdm(train_loader, desc=f"Epoch {epoch:3d}")):
        tf = tf.to(device)
        
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            out = model(tf)
            loss = F.cross_entropy(
                out.view(-1, 2),
                tf.y.repeat_interleave(model.num_layers)
            ) / args.gradient_accumulation_steps
        
        scaler.scale(loss).backward()
        
        if (i + 1) % args.gradient_accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        
        total_loss += loss.item() * args.gradient_accumulation_steps
        
        # Add explicit memory cleanup
        if i % 10 == 0:  # Every 10 batches
            torch.cuda.empty_cache()
            gc.collect()
    
    scheduler.step()
    return total_loss / len(train_loader)

@torch.no_grad()
def evaluate(loader, desc="Eval"):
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

def analyze_per_layer_performance(model, loader, device):
    """Analyze performance of each layer's predictions separately."""
    model.eval()
    layer_correct = torch.zeros(model.num_layers, device=device)
    layer_total = 0
    
    with torch.no_grad():
        for tf in tqdm(loader, desc="Analyzing layer performance"):
            tf = tf.to(device)
            out = model(tf)  # Shape: [batch_size, num_layers, num_classes]
            
            # Calculate accuracy per layer
            for layer in range(model.num_layers):
                layer_preds = out[:, layer].argmax(dim=-1)
                layer_correct[layer] += (layer_preds == tf.y).sum()
            layer_total += len(tf.y)
    
    # Print per-layer accuracy
    print("\nPer-layer accuracy:")
    for layer in range(model.num_layers):
        acc = (layer_correct[layer] / layer_total).item()
        print(f"Layer {layer}: {acc:.4f}")

def analyze_feature_importance(model, loader, device):
    """Analyze which features contribute most to correct predictions."""
    feature_correct = defaultdict(int)
    feature_total = defaultdict(int)
    
    with torch.no_grad():
        for tf in tqdm(loader, desc="Analyzing feature importance"):
            tf = tf.to(device)
            # Get feature attributions (implement based on model architecture)
            attributions = model.get_feature_attributions(tf)
            
            # Track correct predictions per feature
            preds = model(tf).mean(dim=1).argmax(dim=-1)
            correct = (preds == tf.y)
            
            for feat_name, attr in attributions.items():
                feature_correct[feat_name] += (attr * correct).sum().item()
                feature_total[feat_name] += attr.sum().item()
    
    # Print feature importance scores
    print("\nFeature importance scores:")
    for feat_name in feature_correct:
        importance = feature_correct[feat_name] / feature_total[feat_name]
        print(f"{feat_name}: {importance:.4f}")

def analyze_dataset_splits(val_dataset, test_dataset):
    """Analyze feature distributions across validation and test splits."""
    print("\n=== Distribution Analysis ===")
    
    val_frame = val_dataset.tensor_frame
    test_frame = test_dataset.tensor_frame
    
    # Class distribution
    val_y = val_frame.y.cpu().numpy()
    test_y = test_frame.y.cpu().numpy()
    
    print("\nClass Distribution:")
    print("Validation:")
    print(f"- Class 0: {(val_y == 0).sum()} ({(val_y == 0).mean()*100:.1f}%)")
    print(f"- Class 1: {(val_y == 1).sum()} ({(val_y == 1).mean()*100:.1f}%)")
    print("Test:")
    print(f"- Class 0: {(test_y == 0).sum()} ({(test_y == 0).mean()*100:.1f}%)")
    print(f"- Class 1: {(test_y == 1).sum()} ({(test_y == 1).mean()*100:.1f}%)")
    
    # Feature distributions
    print("\nFeature Distributions:")
    for stype, features in val_frame.feat_dict.items():
        if isinstance(features, dict):  # Skip nested structures
            continue
            
        print(f"\nFeature type: {stype}")
        if str(stype) == 'categorical':
            # For categorical features, show value counts
            val_counts = torch.bincount(features.flatten())
            test_counts = torch.bincount(test_frame.feat_dict[stype].flatten())
            
            print("Top 5 most common values:")
            print("Validation:")
            for i in torch.argsort(val_counts, descending=True)[:5]:
                print(f"- Value {i}: {val_counts[i]} ({val_counts[i]/len(val_y)*100:.1f}%)")
            print("Test:")
            for i in torch.argsort(test_counts, descending=True)[:5]:
                print(f"- Value {i}: {test_counts[i]} ({test_counts[i]/len(test_y)*100:.1f}%)")
        else:
            # For numerical features, show statistics
            val_stats = torch.tensor([
                features.float().mean(),
                features.float().std(),
                features.float().min(),
                features.float().max()
            ])
            
            test_stats = torch.tensor([
                test_frame.feat_dict[stype].float().mean(),
                test_frame.feat_dict[stype].float().std(),
                test_frame.feat_dict[stype].float().min(),
                test_frame.feat_dict[stype].float().max()
            ])
            
            print("Validation: mean={:.3f}, std={:.3f}, min={:.3f}, max={:.3f}".format(*val_stats))
            print("Test: mean={:.3f}, std={:.3f}, min={:.3f}, max={:.3f}".format(*test_stats))
            print(f"Max difference: {torch.abs(val_stats - test_stats).max():.3f}")

# Training loop
for epoch in range(start_epoch, args.epochs + 1):
    train_loss = train_epoch(epoch, model, train_loader, optimizer, scheduler, scaler, args)
    train_acc = evaluate(train_loader, "Train")
    val_acc = evaluate(val_loader, "Val")
    test_acc = best_test_acc  # Use previous best test acc unless we improve
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        test_acc = evaluate(test_loader, "Test")
        best_test_acc = test_acc
        best_epoch = epoch
        patience_counter = 0  # Reset patience counter
        
        # Save best model
        print(f"\nNew best model! Saving to {best_model_path}")
        # Save vocabulary information
        vocab_info = {
            'col_stats': dataset.col_stats,
            'col_names_dict': train_tensor_frame.col_names_dict,
            'categorical_dims': {
                col_name: len(stats[torch_frame.data.stats.StatType.COUNT][0])
                for col_name, stats in dataset.col_stats.items()
                if dataset.col_to_stype[col_name] == torch_frame.categorical
            }
        }

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'val_acc': best_val_acc,
            'test_acc': best_test_acc,
            'args': vars(args),
            'vocab_info': vocab_info,  # Add vocabulary information
        }, best_model_path)
    else:
        patience_counter += 1  # Increment patience counter
    
    # Log metrics to CSV
    csv_logger.writerow([epoch, scheduler.get_last_lr()[0], train_loss, train_acc, val_acc, test_acc])
    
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
    
    print(f"Epoch {epoch:3d} - "
          f"LR: {scheduler.get_last_lr()[0]:.2e}, "
          f"Train Loss: {train_loss:.4f}, "
          f"Train Acc: {train_acc:.4f}, "
          f"Val Acc: {val_acc:.4f}, "
          f"Best Test: {best_test_acc:.4f}")
    
    # Early stopping check
    if patience_counter >= args.patience:
        print(f"\nEarly stopping triggered! No improvement for {args.patience} epochs.")
        print(f"Best validation accuracy was {best_val_acc:.4f} at epoch {best_epoch}")
        break
    
    # Clear memory after epoch
    gc.collect()
    torch.cuda.empty_cache()

print(f"\nFinal Results:")
print(f"Best Val Acc: {best_val_acc:.4f}")
print(f"Best Test Acc: {best_test_acc:.4f}")
print(f"Best Epoch: {best_epoch}")
print(f"Best model saved to: {best_model_path}")
print(f"Final checkpoint saved to: {checkpoint_path}")
print(f"Training log saved to: {log_dir}")

# Analyze model performance
analyze_per_layer_performance(model, train_loader, device)
analyze_feature_importance(model, train_loader, device)

# Add distribution analysis
analyze_dataset_splits(val_dataset, test_dataset) 