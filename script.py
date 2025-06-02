import os
import numpy as np
import torch
from torch_frame.datasets import AndroidSecurity

def detailed_dataset_debug():
    """Detailed debugging to find where data is being lost."""
    
    print("=== DETAILED DATASET DEBUGGING ===")
    
    # Load dataset
    path = os.path.join(os.getcwd(), "data", "android_security")
    dataset = AndroidSecurity(root=path)
    
    print(f"1. Dataset object created")
    print(f"   Has df attribute: {hasattr(dataset, 'df')}")
    print(f"   Has tensor_frame: {hasattr(dataset, 'tensor_frame')}")
    
    # Check raw data file
    data_files = []
    if os.path.exists(path):
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith(('.csv', '.parquet', '.json')):
                    full_path = os.path.join(root, file)
                    size = os.path.getsize(full_path)
                    data_files.append((full_path, size))
    
    print(f"\n2. Raw data files found:")
    for file_path, size in data_files:
        print(f"   {file_path}: {size:,} bytes")
    
    # Try to access length before materialization
    try:
        len_before = len(dataset)
        print(f"\n3. Dataset length before materialization: {len_before:,}")
    except Exception as e:
        print(f"\n3. Cannot get length before materialization: {e}")
    
    # Check if dataset has df before materialization
    if hasattr(dataset, 'df') and dataset.df is not None:
        print(f"4. DataFrame exists before materialization: {dataset.df.shape}")
        print(f"   Columns: {list(dataset.df.columns)}")
        print(f"   Memory usage: {dataset.df.memory_usage().sum() / 1024**2:.1f} MB")
    else:
        print(f"4. No DataFrame before materialization")
    
    # Materialize step by step
    print(f"\n5. Starting materialization...")
    
    # Hook into the materialization process to see what's happening
    original_process = None
    if hasattr(dataset, 'process'):
        original_process = dataset.process
        
        def debug_process():
            print(f"   5a. Process method called")
            if hasattr(dataset, 'df') and dataset.df is not None:
                print(f"       DataFrame before process: {dataset.df.shape}")
            
            result = original_process()
            
            if hasattr(dataset, 'df') and dataset.df is not None:
                print(f"       DataFrame after process: {dataset.df.shape}")
            
            return result
        
        dataset.process = debug_process
    
    with torch.device('cpu'):
        dataset.materialize()
    
    print(f"\n6. After materialization:")
    print(f"   Dataset length: {len(dataset):,}")
    
    if hasattr(dataset, 'df') and dataset.df is not None:
        df = dataset.df
        print(f"   DataFrame shape: {df.shape}")
        print(f"   DataFrame columns: {list(df.columns)}")
        print(f"   DataFrame dtypes:\n{df.dtypes}")
        print(f"   DataFrame memory: {df.memory_usage().sum() / 1024**2:.1f} MB")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"   Missing values:")
            for col, count in missing_counts.items():
                if count > 0:
                    print(f"     {col}: {count:,} ({count/len(df)*100:.1f}%)")
        
        # Check class distribution
        if 'y' in df.columns:
            class_dist = df['y'].value_counts().sort_index()
            print(f"   Class distribution:")
            for cls, count in class_dist.items():
                print(f"     Class {cls}: {count:,} ({count/len(df)*100:.1f}%)")
        elif hasattr(dataset, 'y') and dataset.y is not None:
            try:
                y_tensor = dataset.y
                if hasattr(y_tensor, 'unique'):
                    unique_vals, counts = torch.unique(y_tensor, return_counts=True)
                    print(f"   Class distribution from tensor:")
                    for val, count in zip(unique_vals, counts):
                        print(f"     Class {val.item()}: {count.item():,}")
            except Exception as e:
                print(f"   Could not analyze y tensor: {e}")
    
    # Check tensor_frame
    if hasattr(dataset, 'tensor_frame') and dataset.tensor_frame is not None:
        tf = dataset.tensor_frame
        print(f"   TensorFrame exists: {type(tf)}")
        if hasattr(tf, 'y') and tf.y is not None:
            print(f"   TensorFrame y shape: {tf.y.shape}")
    
    # Now check our indices
    print(f"\n7. Checking saved indices against current dataset:")
    indices_dir = 'indices'
    
    if os.path.exists(indices_dir):
        for size in ['10000', '100000']:
            train_file = f'train_indices_{size}.npy'
            if os.path.exists(os.path.join(indices_dir, train_file)):
                indices = np.load(os.path.join(indices_dir, train_file))
                current_size = len(dataset)
                
                print(f"   {size} dataset indices:")
                print(f"     Saved indices: {len(indices):,}")
                print(f"     Max index: {indices.max():,}")
                print(f"     Current dataset size: {current_size:,}")
                print(f"     Valid indices: {(indices < current_size).sum():,}")
                print(f"     Invalid indices: {(indices >= current_size).sum():,}")
                
                if indices.max() >= current_size:
                    print(f"     ❌ PROBLEM: Max index ({indices.max():,}) >= dataset size ({current_size:,})")
                    print(f"     This means indices were created for a different/larger dataset!")

if __name__ == "__main__":
    detailed_dataset_debug()