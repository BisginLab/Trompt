#!/usr/bin/env python3
"""
Debug script to understand the dataset and checkpoint structure
Run this first to understand what's available
"""

import sys
import os
import torch
import numpy as np
import pandas as pd
from datetime import datetime
import glob
from pathlib import Path

from torch_frame.data import DataLoader
from torch_frame.datasets import AndroidSecurity
from torch_frame.nn import Trompt

def debug_dataset_structure():
    """Debug the dataset structure to understand available attributes"""
    print("="*80)
    print("DEBUGGING DATASET STRUCTURE")
    print("="*80)
    
    # Load AndroidSecurity dataset
    data_dir = os.path.join(os.getcwd(), "data", "android_security")
    print(f"Loading AndroidSecurity from: {data_dir}")
    
    try:
        android_dataset = AndroidSecurity(root=data_dir)
        print(f"✅ AndroidSecurity loaded successfully")
        
        # Print all attributes
        print(f"\nAndroidSecurity attributes:")
        for attr in sorted(dir(android_dataset)):
            if not attr.startswith('_'):
                try:
                    value = getattr(android_dataset, attr)
                    if not callable(value):
                        print(f"  {attr}: {type(value)} = {value}")
                    else:
                        print(f"  {attr}: {type(value)} (method)")
                except Exception as e:
                    print(f"  {attr}: Error accessing - {e}")
        
        # Try to materialize
        print(f"\n--- Materializing AndroidSecurity ---")
        with torch.device('cpu'):
            android_dataset.materialize()
        
        print(f"After materialization:")
        print(f"  col_stats: {type(android_dataset.col_stats)}")
        print(f"  col_stats keys: {list(android_dataset.col_stats.keys())}")
        
        # Check if col_names_dict exists
        if hasattr(android_dataset, 'col_names_dict'):
            print(f"  col_names_dict: {type(android_dataset.col_names_dict)}")
            print(f"  col_names_dict: {android_dataset.col_names_dict}")
        else:
            print(f"  ❌ col_names_dict not found")
            
        # Check tensor_frame
        if hasattr(android_dataset, 'tensor_frame'):
            print(f"  tensor_frame: {type(android_dataset.tensor_frame)}")
            tf_attrs = [attr for attr in dir(android_dataset.tensor_frame) if not attr.startswith('_')]
            print(f"  tensor_frame attributes: {tf_attrs}")
        
        return android_dataset
        
    except Exception as e:
        print(f"❌ Error loading AndroidSecurity: {e}")
        import traceback
        traceback.print_exc()
        return None

def debug_custom_dataset():
    """Debug custom dataset creation"""
    print("\n" + "="*80)
    print("DEBUGGING CUSTOM DATASET CREATION")
    print("="*80)
    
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
    
    # Load data
    data_dir = os.path.join(os.getcwd(), "data", "android_security")
    csv_path = os.path.join(data_dir, 'corrected_permacts.csv')
    
    print(f"Loading CSV from: {csv_path}")
    if not os.path.exists(csv_path):
        print(f"❌ CSV file not found!")
        return None
        
    df = pd.read_csv(csv_path, usecols=SELECTED_FEATURES + ['status'])
    print(f"✅ Loaded dataframe with shape: {df.shape}")
    
    # Take small sample for testing
    sample_df = df.head(1000).copy().dropna()
    print(f"Sample dataframe shape: {sample_df.shape}")
    
    # Get column type mappings
    android_dataset = AndroidSecurity(root=data_dir)
    col_to_stype = android_dataset.col_to_stype
    print(f"Column to stype mapping: {col_to_stype}")
    
    # Create Dataset
    from torch_frame.data import Dataset
    
    print(f"\n--- Creating Dataset ---")
    try:
        dataset = Dataset(sample_df, col_to_stype, target_col='status')
        print(f"✅ Dataset created successfully")
        
        print(f"\nDataset attributes before materialization:")
        for attr in sorted(dir(dataset)):
            if not attr.startswith('_'):
                try:
                    value = getattr(dataset, attr)
                    if not callable(value):
                        print(f"  {attr}: {type(value)}")
                    else:
                        print(f"  {attr}: {type(value)} (method)")
                except Exception as e:
                    print(f"  {attr}: Error - {e}")
        
        print(f"\n--- Materializing Dataset ---")
        dataset.materialize()
        
        print(f"\nDataset attributes after materialization:")
        for attr in sorted(dir(dataset)):
            if not attr.startswith('_'):
                try:
                    value = getattr(dataset, attr)
                    if not callable(value):
                        if attr in ['col_stats', 'tensor_frame']:
                            print(f"  {attr}: {type(value)}")
                        else:
                            print(f"  {attr}: {type(value)} = {value}")
                    else:
                        print(f"  {attr}: {type(value)} (method)")
                except Exception as e:
                    print(f"  {attr}: Error - {e}")
        
        # Check for col_names_dict access patterns
        print(f"\n--- Checking col_names_dict access patterns ---")
        
        # Pattern 1: Direct access
        if hasattr(dataset, 'col_names_dict'):
            print(f"✅ dataset.col_names_dict exists: {dataset.col_names_dict}")
        else:
            print(f"❌ dataset.col_names_dict does not exist")
        
        # Pattern 2: Through tensor_frame
        if hasattr(dataset, 'tensor_frame'):
            if hasattr(dataset.tensor_frame, 'col_names_dict'):
                print(f"✅ dataset.tensor_frame.col_names_dict exists: {dataset.tensor_frame.col_names_dict}")
            else:
                print(f"❌ dataset.tensor_frame.col_names_dict does not exist")
        
        # Pattern 3: Through convert_to_tensor_frame
        if hasattr(dataset, 'convert_to_tensor_frame'):
            print(f"✅ dataset.convert_to_tensor_frame exists: {type(dataset.convert_to_tensor_frame)}")
            if hasattr(dataset.convert_to_tensor_frame, 'col_names_dict'):
                print(f"✅ dataset.convert_to_tensor_frame.col_names_dict exists: {dataset.convert_to_tensor_frame.col_names_dict}")
            else:
                print(f"❌ dataset.convert_to_tensor_frame.col_names_dict does not exist")
                # Print attributes of convert_to_tensor_frame
                conv_attrs = [attr for attr in dir(dataset.convert_to_tensor_frame) if not attr.startswith('_')]
                print(f"convert_to_tensor_frame attributes: {conv_attrs}")
        else:
            print(f"❌ dataset.convert_to_tensor_frame does not exist")
        
        return dataset
        
    except Exception as e:
        print(f"❌ Error creating/materializing dataset: {e}")
        import traceback
        traceback.print_exc()
        return None

def debug_checkpoint_structure():
    """Debug checkpoint structure"""
    print("\n" + "="*80)
    print("DEBUGGING CHECKPOINT STRUCTURE")
    print("="*80)
    
    checkpoint_base_dir = './checkpoints'
    if not os.path.exists(checkpoint_base_dir):
        print(f"❌ Checkpoint directory {checkpoint_base_dir} not found")
        return
    
    # Find a checkpoint file
    run_dirs = [d for d in os.listdir(checkpoint_base_dir) if d.startswith('run_')]
    print(f"Found {len(run_dirs)} run directories")
    
    # Look for any checkpoint file
    checkpoint_path = None
    for run_dir in run_dirs[:3]:  # Check first 3
        run_path = os.path.join(checkpoint_base_dir, run_dir)
        model_files = glob.glob(os.path.join(run_path, '*.pt'))
        if model_files:
            checkpoint_path = model_files[0]
            print(f"Found checkpoint: {checkpoint_path}")
            break
    
    if not checkpoint_path:
        print(f"❌ No checkpoint files found")
        return
    
    # Load and inspect checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print(f"✅ Checkpoint loaded successfully")
        
        print(f"\nCheckpoint keys: {list(checkpoint.keys())}")
        
        for key, value in checkpoint.items():
            if key == 'model_state_dict':
                print(f"  {key}: {type(value)} with {len(value)} parameters")
                # Print some parameter shapes
                param_shapes = [(k, v.shape) for k, v in list(value.items())[:5]]
                print(f"    First 5 parameter shapes: {param_shapes}")
                
                # Look for embedding weights to understand vocabulary size
                emb_params = [(k, v.shape) for k, v in value.items() if 'emb.weight' in k]
                if emb_params:
                    print(f"    Embedding parameter shapes: {emb_params}")
            else:
                print(f"  {key}: {type(value)} = {value}")
        
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()

def debug_indices():
    """Debug available indices"""
    print("\n" + "="*80)
    print("DEBUGGING INDICES")
    print("="*80)
    
    indices_dir = 'indices'
    if not os.path.exists(indices_dir):
        print(f"❌ Indices directory {indices_dir} not found")
        return
    
    index_files = glob.glob(os.path.join(indices_dir, '*.npy'))
    print(f"Found {len(index_files)} index files:")
    
    for index_file in sorted(index_files):
        try:
            indices = np.load(index_file)
            filename = os.path.basename(index_file)
            print(f"  {filename}: shape={indices.shape}, min={indices.min()}, max={indices.max()}")
        except Exception as e:
            print(f"  {index_file}: Error loading - {e}")

def debug_model_creation():
    """Debug model creation with different vocabulary sizes"""
    print("\n" + "="*80)
    print("DEBUGGING MODEL CREATION")
    print("="*80)
    
    # Test different vocabulary sizes
    test_cases = [
        {"name": "Small vocab", "vocab_size": 100},
        {"name": "Medium vocab", "vocab_size": 400},
        {"name": "Large vocab", "vocab_size": 500},
    ]
    
    # Create dummy col_stats and col_names_dict
    from torch_frame.data.stats import StatType
    import torch_frame
    
    dummy_col_stats = {
        'test_col': {
            StatType.COUNT: ([f'cat_{i}' for i in range(100)], [1] * 100)
        }
    }
    
    dummy_col_names_dict = {
        torch_frame.categorical: ['test_col'],
        torch_frame.numerical: []
    }
    
    for test_case in test_cases:
        print(f"\n--- Testing {test_case['name']} (vocab_size={test_case['vocab_size']}) ---")
        
        # Modify col_stats for this test
        test_col_stats = {
            'test_col': {
                StatType.COUNT: ([f'cat_{i}' for i in range(test_case['vocab_size'])], [1] * test_case['vocab_size'])
            }
        }
        
        try:
            model = Trompt(
                channels=48,
                num_prompts=48,
                num_layers=8,
                out_channels=2,
                col_stats=test_col_stats,
                col_names_dict=dummy_col_names_dict
            )
            print(f"✅ Model created successfully")
            
            # Print embedding layer info
            for name, param in model.named_parameters():
                if 'emb.weight' in name:
                    print(f"  {name}: {param.shape}")
                    
        except Exception as e:
            print(f"❌ Error creating model: {e}")

def main():
    print("PyTorch-Frame Evaluation Debug Script")
    print("=" * 80)
    
    # Debug dataset structure
    android_dataset = debug_dataset_structure()
    
    # Debug custom dataset creation
    custom_dataset = debug_custom_dataset()
    
    # Debug checkpoint structure
    debug_checkpoint_structure()
    
    # Debug available indices
    debug_indices()
    
    # Debug model creation
    debug_model_creation()
    
    print("\n" + "="*80)
    print("DEBUG COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()