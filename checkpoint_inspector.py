#!/usr/bin/env python3
"""Comprehensive checkpoint inspection to find working checkpoints and vocabulary info."""

import torch
import glob
import os
from pathlib import Path
import traceback

def inspect_checkpoint(checkpoint_path):
    """Inspect a single checkpoint file."""
    print(f"\n{'='*80}")
    print(f"INSPECTING: {checkpoint_path}")
    print(f"{'='*80}")
    
    try:
        # Try different loading methods
        checkpoint = None
        loading_methods = [
            lambda: torch.load(checkpoint_path, map_location='cpu', weights_only=False),
            lambda: torch.load(checkpoint_path, map_location='cpu'),
            lambda: torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        ]
        
        for i, method in enumerate(loading_methods):
            try:
                checkpoint = method()
                print(f"✅ Loaded successfully with method {i+1}")
                break
            except Exception as e:
                print(f"❌ Method {i+1} failed: {e}")
                
        if checkpoint is None:
            print("🔥 ALL LOADING METHODS FAILED - CHECKPOINT CORRUPTED")
            return None
            
        # Inspect checkpoint contents
        print(f"\n📁 Checkpoint keys: {list(checkpoint.keys())}")
        
        # Look for vocabulary/config info
        vocab_info = {}
        
        if 'config' in checkpoint:
            config = checkpoint['config']
            print(f"\n⚙️ Config found:")
            for key, value in config.items():
                print(f"  {key}: {value}")
                if 'vocab' in key.lower() or 'cat' in key.lower():
                    vocab_info[key] = value
        
        # Check model state dict for embedding sizes
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            
            # Find all embedding layers
            embedding_info = {}
            for key, tensor in state_dict.items():
                if 'emb.weight' in key and 'categorical' in key:
                    shape = tensor.shape
                    embedding_info[key] = {
                        'shape': shape,
                        'vocab_size': shape[0],
                        'emb_dim': shape[1]
                    }
            
            if embedding_info:
                print(f"\n🔤 Embedding layers found:")
                for key, info in embedding_info.items():
                    print(f"  {key}:")
                    print(f"    Vocabulary size: {info['vocab_size']}")
                    print(f"    Embedding dim: {info['emb_dim']}")
                    
        # Other useful info
        useful_keys = ['epoch', 'val_acc', 'test_acc', 'vocabulary_approach', 'dataset_size', 'train_indices', 'val_indices', 'test_indices']
        found_info = {}
        for key in useful_keys:
            if key in checkpoint:
                found_info[key] = checkpoint[key]
                
        if found_info:
            print(f"\n📊 Additional info:")
            for key, value in found_info.items():
                if isinstance(value, (int, float, str)):
                    print(f"  {key}: {value}")
                else:
                    print(f"  {key}: {type(value)} (shape: {getattr(value, 'shape', 'N/A')})")
        
        return {
            'checkpoint_path': checkpoint_path,
            'status': 'WORKING',
            'vocab_info': vocab_info,
            'embedding_info': embedding_info,
            'other_info': found_info
        }
        
    except Exception as e:
        print(f"🔥 CRITICAL ERROR: {e}")
        print(f"Traceback: {traceback.format_exc()}")
        return {
            'checkpoint_path': checkpoint_path,
            'status': 'CORRUPTED',
            'error': str(e)
        }

def main():
    print("🔍 COMPREHENSIVE CHECKPOINT INSPECTOR")
    print("="*100)
    
    # Find all checkpoint files with the new naming pattern
    checkpoint_patterns = [
        './checkpoints/run_*/best_model_*_realistic.pt',
        './checkpoints/run_*/best_model_*_consistent.pt',
        './checkpoints/run_*/best_model.pt',  # Legacy pattern
        './checkpoints/run_*/*.pt'  # Any .pt file
    ]
    
    all_checkpoints = set()
    for pattern in checkpoint_patterns:
        all_checkpoints.update(glob.glob(pattern))
    
    working_checkpoints = []
    corrupted_checkpoints = []
    
    print(f"Found {len(all_checkpoints)} checkpoint files to inspect...")
    
    for checkpoint_path in sorted(all_checkpoints):
        result = inspect_checkpoint(checkpoint_path)
        
        if result:
            if result['status'] == 'WORKING':
                working_checkpoints.append(result)
            else:
                corrupted_checkpoints.append(result)
    
    # Summary
    print(f"\n{'='*100}")
    print("📋 INSPECTION SUMMARY")
    print(f"{'='*100}")
    
    print(f"✅ Working checkpoints: {len(working_checkpoints)}")
    for cp in working_checkpoints:
        path_parts = cp['checkpoint_path'].split('/')
        run_name = path_parts[-2] if len(path_parts) > 1 else 'unknown'
        file_name = path_parts[-1]
        print(f"  - {run_name}/{file_name}")
        
        # Show vocab sizes if available
        if cp['embedding_info']:
            for emb_key, emb_info in cp['embedding_info'].items():
                print(f"    📏 Vocab size: {emb_info['vocab_size']}")
    
    print(f"\n❌ Corrupted checkpoints: {len(corrupted_checkpoints)}")
    for cp in corrupted_checkpoints:
        path_parts = cp['checkpoint_path'].split('/')
        run_name = path_parts[-2] if len(path_parts) > 1 else 'unknown'
        file_name = path_parts[-1]
        print(f"  - {run_name}/{file_name} - {cp['error']}")
    
    # Show vocabulary approach analysis
    print(f"\n🧠 VOCABULARY ANALYSIS")
    print(f"{'='*50}")
    
    vocab_sizes_by_approach = {}
    for cp in working_checkpoints:
        if cp['embedding_info']:
            # Extract approach from path
            path = cp['checkpoint_path']
            if 'realistic' in path:
                approach = 'realistic'
            elif 'consistent' in path:
                approach = 'consistent'
            else:
                approach = 'unknown'
            
            # Extract dataset size
            if '10k' in path:
                size = '10k'
            elif '100k' in path:
                size = '100k'
            elif 'full' in path:
                size = 'full'
            else:
                size = 'unknown'
            
            key = f"{size}_{approach}"
            vocab_size = list(cp['embedding_info'].values())[0]['vocab_size']
            vocab_sizes_by_approach[key] = vocab_size
    
    for key, size in vocab_sizes_by_approach.items():
        print(f"  {key}: {size} categories")
    
    print(f"\n{'='*100}")
    
    return working_checkpoints, corrupted_checkpoints

if __name__ == "__main__":
    working, corrupted = main()