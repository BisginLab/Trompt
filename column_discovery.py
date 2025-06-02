#!/usr/bin/env python3
"""Quick script to discover actual CSV columns and check training script."""

import pandas as pd
import os
import re

print("🔍 DISCOVERING ACTUAL DATA STRUCTURE")
print("="*60)

# Check CSV structure
csv_path = 'data/android_security/corrected_permacts.csv'
if os.path.exists(csv_path):
    print(f"📄 Reading CSV: {csv_path}")
    df = pd.read_csv(csv_path, nrows=5)
    
    print(f"\n📊 CSV Shape: {df.shape}")
    print(f"📋 Available columns ({len(df.columns)} total):")
    for i, col in enumerate(df.columns):
        print(f"  {i:2}: '{col}'")
    
    print(f"\n🎯 Target column candidates:")
    target_candidates = [col for col in df.columns if any(word in col.lower() 
                        for word in ['status', 'label', 'target', 'class', 'malware'])]
    for col in target_candidates:
        print(f"  - {col}")
        if col in df.columns:
            print(f"    Values: {df[col].value_counts().to_dict()}")
else:
    print(f"❌ CSV file not found: {csv_path}")

# Check training script for actual feature usage
print(f"\n🔧 CHECKING TRAINING SCRIPT")
print("="*40)

training_files = [f for f in os.listdir('.') if f.startswith('train') and f.endswith('.py')]
if training_files:
    training_file = training_files[0]  # Use first training file found
    print(f"📜 Found training script: {training_file}")
    
    with open(training_file, 'r') as f:
        content = f.read()
    
    # Look for feature definitions
    feature_patterns = [
        r'SELECTED_FEATURES\s*=\s*\[(.*?)\]',
        r'usecols\s*=\s*\[(.*?)\]',
        r'features\s*=\s*\[(.*?)\]'
    ]
    
    for pattern in feature_patterns:
        matches = re.findall(pattern, content, re.DOTALL)
        if matches:
            print(f"\n✅ Found feature definition:")
            features_str = matches[0]
            # Extract individual features
            features = re.findall(r"'([^']+)'", features_str)
            print(f"Features used in training ({len(features)} total):")
            for i, feature in enumerate(features):
                print(f"  {i:2}: '{feature}'")
            break
    else:
        print("❌ No feature definitions found in training script")
        
    # Look for CSV loading
    csv_patterns = [
        r'pd\.read_csv\([^)]+\)',
        r'\.read_csv\([^)]+\)'
    ]
    
    for pattern in csv_patterns:
        matches = re.findall(pattern, content)
        if matches:
            print(f"\n📥 CSV loading statements:")
            for match in matches[:3]:  # Show first 3
                print(f"  {match}")
            break

else:
    print("❌ No training script found")

print(f"\n💡 SOLUTION:")
print("="*20)
print("1. Use the EXACT same column names as your training script")
print("2. Copy the SELECTED_FEATURES list from your working training script")
print("3. Make sure target column name matches (probably 'status' or 'label')")