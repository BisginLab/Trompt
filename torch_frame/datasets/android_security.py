from __future__ import annotations

import os
import pandas as pd
import numpy as np
from pandas.api.types import is_numeric_dtype
import torch
import gc
from sklearn.model_selection import train_test_split

import torch_frame
from torch_frame.data import Dataset
from torch_frame.typing import NAStrategy
from torch_frame.data.stats import StatType


class AndroidSecurity(Dataset):
    """Android Security dataset for malware detection using permissions and activities.
    
    The dataset contains various features about Android apps including their permissions,
    activities, and metadata, with a binary classification target indicating whether
    the app is malicious (1) or benign (0).
    """
    
    def __init__(self, root: str) -> None:
        """Initialize the dataset."""
        self.root = root
        
        print("Loading dataset...")
        csv_path = os.path.join(root, 'corrected_permacts.csv')
        
        # Initialize mappings before loading data
        self.col_to_stype = {}
        self._col_names_dict = {
            torch_frame.categorical: [],
            torch_frame.numerical: []
        }
        
        # Define features
        self.selected_features = [
            'ContentRating', 'Genre', 'CurrentVersion', 'AndroidVersion', 
            'DeveloperCategory', 'lowest_android_version', 'highest_android_version',
            'privacy_policy_link', 'developer_website', 'days_since_last_update',
            'isSpamming', 'max_downloads_log', 'LenWhatsNew', 'PHONE',
            'OneStarRatings', 'developer_address', 'FourStarRatings', 'intent',
            'ReviewsAverage', 'STORAGE', 'LastUpdated', 'TwoStarRatings',
            'LOCATION', 'FiveStarRatings', 'ThreeStarRatings'
        ]
        
        categorical_features = [
            'ContentRating', 'Genre', 'CurrentVersion', 'AndroidVersion',
            'DeveloperCategory', 'lowest_android_version', 'highest_android_version'
        ]
        
        # Read data with specific dtypes
        dtype_dict = {col: 'float32' for col in self.selected_features}
        for col in categorical_features:
            dtype_dict[col] = 'category'  # Use category dtype for categorical columns
        dtype_dict['status'] = 'int64'
        
        df = pd.read_csv(csv_path, usecols=self.selected_features + ['status'], dtype=dtype_dict)
        print(f"Loaded dataframe with shape: {df.shape}")
        
        # Balance dataset
        status_array = df['status'].values
        class_0_indices = np.where(status_array == 0)[0]
        class_1_indices = np.where(status_array == 1)[0]
        
        print(f"\nInitial class distribution:")
        print(f"Class 0: {len(class_0_indices)}")
        print(f"Class 1: {len(class_1_indices)}")
        
        # Increase sample size significantly
        target_per_class = 25000  # Increase from 10000
        
        # Add class weights to handle imbalance
        total_samples = len(class_0_indices) + len(class_1_indices)
        class_weights = torch.tensor([
            total_samples / (2 * len(class_0_indices)),
            total_samples / (2 * len(class_1_indices))
        ])
        self.class_weights = class_weights
        
        # Use stratified sampling for better representation
        def stratified_sample(indices, n):
            df_subset = df.iloc[indices]
            return df_subset.groupby(
                ['ContentRating', 'Genre'], 
                observed=True,
                group_keys=False
            ).apply(
                lambda x: x.sample(
                    min(len(x), n//len(df_subset.groupby(['ContentRating', 'Genre'], observed=True)))
                )
            ).index.values
        
        sampled_class_0 = stratified_sample(class_0_indices, target_per_class)
        sampled_class_1 = stratified_sample(class_1_indices, target_per_class)
        sampled_indices = np.concatenate([sampled_class_0, sampled_class_1])
        np.random.shuffle(sampled_indices)
        
        df = df.iloc[sampled_indices].reset_index(drop=True)
        
        # Process features with explicit type checking
        print("\nProcessing features...")
        for col in self.selected_features:
            if col in categorical_features:
                print(f"Processing categorical: {col}")
                # Ensure categorical features are properly converted to integers
                df[col] = pd.Categorical(df[col]).codes.astype('int64')
                # Verify conversion
                assert df[col].dtype == 'int64', f"Column {col} is not int64: {df[col].dtype}"
                assert not df[col].isna().any(), f"Column {col} contains NaN values"
                self.col_to_stype[col] = torch_frame.categorical
                self._col_names_dict[torch_frame.categorical].append(col)
            else:
                print(f"Processing numerical: {col}")
                df[col] = pd.to_numeric(df[col], errors='coerce').astype('float32')
                assert df[col].dtype == 'float32', f"Column {col} is not float32: {df[col].dtype}"
                self.col_to_stype[col] = torch_frame.numerical
                self._col_names_dict[torch_frame.numerical].append(col)
        
        # Process target column
        self.target_col = 'status'
        df[self.target_col] = df[self.target_col].astype('int64')
        assert df[self.target_col].dtype == 'int64', f"Target column is not int64: {df[self.target_col].dtype}"
        self.col_to_stype[self.target_col] = torch_frame.categorical
        
        # Create splits
        y = df[self.target_col].values
        train_size = int(0.7 * len(df))
        val_size = int(0.15 * len(df))
        
        train_indices, temp_indices = train_test_split(
            np.arange(len(df)), 
            train_size=train_size,
            stratify=y,
            random_state=42
        )
        
        val_indices, test_indices = train_test_split(
            temp_indices,
            train_size=val_size,
            stratify=y[temp_indices],
            random_state=42
        )
        
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.test_indices = test_indices
        
        # Initialize base class with processed dataframe
        print("\nInitializing base class...")
        super().__init__(df, self.col_to_stype, target_col=self.target_col)
        
        # Initialize stats
        self._initialize_stats()
        
        print("\nDataset initialization complete!")
        print(f"Total samples: {len(df)}")
        print(f"Categorical features: {len(self._col_names_dict[torch_frame.categorical])}")
        print(f"Numerical features: {len(self._col_names_dict[torch_frame.numerical])}")
    
    def _initialize_stats(self):
        """Initialize column statistics for the dataset."""
        print("\nComputing column statistics...")
        
        self._col_stats = {}
        for col, stype in self.col_to_stype.items():
            if stype == torch_frame.categorical:
                # For categorical columns, compute value counts
                valid_data = self.df[~self.df[col].isna()]
                if len(valid_data) > 0:
                    valid_data[col] = valid_data[col].astype('category')  # Use category type
                    value_counts = valid_data[col].value_counts()
                    values = value_counts.index.tolist()
                    counts = value_counts.values.tolist()
                    self._col_stats[col] = {
                        StatType.COUNT: (values, counts)
                    }
                else:
                    self._col_stats[col] = {
                        StatType.COUNT: ([], [])
                    }
            
            elif stype == torch_frame.numerical:
                # For numerical columns, compute statistics on non-NaN values
                values = self.df[col].values
                finite_mask = np.isfinite(values)
                if finite_mask.any():
                    finite_values = values[finite_mask].astype('float32')  # Use float32
                    mean = float(np.mean(finite_values))
                    std = float(np.std(finite_values))
                    min_val = float(np.min(finite_values))
                    max_val = float(np.max(finite_values))
                    self._col_stats[col] = {
                        StatType.MEAN: mean,
                        StatType.STD: std,
                        StatType.QUANTILES: [
                            min_val,
                            mean - std,
                            mean,
                            mean + std,
                            max_val
                        ]
                    }
                else:
                    self._col_stats[col] = {
                        StatType.MEAN: np.nan,
                        StatType.STD: np.nan,
                        StatType.QUANTILES: [np.nan] * 5
                    }
        
        print("\nStatistics computation complete!")
        gc.collect()  # Clean up memory after computing stats
    
    def get_split_datasets(self):
        """Returns train, validation and test datasets using the saved indices."""
        print("\nCreating tensor frames...")
        
        def create_and_verify_dataset(indices, name):
            print(f"\nProcessing {name} split...")
            split_df = self.df.iloc[indices].copy()
            
            # Verify DataFrame types before conversion
            for col, stype in self.col_to_stype.items():
                if stype == torch_frame.categorical:
                    print(f"Converting {col} to categorical...")
                    # Force conversion to int64 and handle any invalid values
                    split_df[col] = pd.to_numeric(split_df[col], errors='coerce')
                    split_df[col] = split_df[col].fillna(-1)  # Use -1 for NaN values
                    split_df[col] = split_df[col].astype('int64')
                    
                    # Verify conversion
                    assert split_df[col].dtype == 'int64', f"{col} not int64: {split_df[col].dtype}"
                    print(f"- {col} range: [{split_df[col].min()}, {split_df[col].max()}]")
                    print(f"- {col} unique values: {split_df[col].nunique()}")
                else:
                    split_df[col] = split_df[col].astype('float32')
            
            # Create dataset
            dataset = Dataset(split_df, self.col_to_stype, target_col=self.target_col)
            
            # Set NA strategy for categorical columns
            dataset.na_strategy = NAStrategy.ZEROS  # This ensures NaN values are handled consistently
            
            # Materialize and verify
            print(f"Materializing {name} dataset...")
            dataset.materialize()
            
            # Verify tensor types and values
            print(f"\nVerifying {name} tensor types...")
            for stype, tensor in dataset._tensor_frame.feat_dict.items():
                if stype == torch_frame.categorical:
                    print(f"Checking categorical tensor...")
                    print(f"- Shape: {tensor.shape}")
                    print(f"- Dtype: {tensor.dtype}")
                    print(f"- Device: {tensor.device}")
                    print(f"- Range: [{tensor.min().item()}, {tensor.max().item()}]")
                    print(f"- Unique values: {tensor.unique().numel()}")
                    
                    # Force tensor to long type if needed
                    if tensor.dtype != torch.long:
                        print(f"Converting tensor from {tensor.dtype} to torch.long")
                        dataset._tensor_frame.feat_dict[stype] = tensor.long()
                    
                    # Final verification
                    assert dataset._tensor_frame.feat_dict[stype].dtype == torch.long, \
                        f"Categorical tensor wrong dtype: {dataset._tensor_frame.feat_dict[stype].dtype}"
                else:
                    print(f"Checking numerical tensor...")
                    print(f"- Shape: {tensor.shape}")
                    print(f"- Dtype: {tensor.dtype}")
                    print(f"- Device: {tensor.device}")
            
            return dataset
        
        train_dataset = create_and_verify_dataset(self.train_indices, "Train")
        val_dataset = create_and_verify_dataset(self.val_indices, "Val")
        test_dataset = create_and_verify_dataset(self.test_indices, "Test")
        
        return train_dataset, val_dataset, test_dataset

    @property
    def col_names_dict(self) -> dict:
        """Dictionary mapping column names to their indices."""
        return self._col_names_dict

class StreamingDataset(Dataset):
    """A wrapper that provides streaming access to a subset of the data."""
    
    def __init__(self, parent_dataset, indices, chunk_size):
        """Initialize the streaming dataset.
        
        Args:
            parent_dataset: The parent AndroidSecurity dataset
            indices: Array of indices to use from the parent dataset
            chunk_size: Size of chunks to load at a time
        """
        self.parent = parent_dataset
        self.indices = indices
        self.chunk_size = chunk_size
        self.current_chunk = None
        self.current_chunk_start = None
        self.current_chunk_end = None
        
        # Inherit properties from parent
        self.root = parent_dataset.root  # This is the base path
        self.csv_path = os.path.join(self.root, 'corrected_permacts.csv')  # Full path to CSV
        self.selected_features = parent_dataset.selected_features
        self.col_to_stype = parent_dataset.col_to_stype
        self._col_stats = parent_dataset._col_stats
        self.target_col = parent_dataset.target_col
        
        # Initialize materialization state
        self._is_materialized = False
        self._tensor_frame = None
        
        # Sort indices for more efficient reading
        self.indices = np.sort(indices)
        
        # Create chunks mapping for efficient access
        self.chunk_boundaries = []
        for i in range(0, len(self.indices), chunk_size):
            self.chunk_boundaries.append((i, min(i + chunk_size, len(self.indices))))
    
    @property
    def is_materialized(self) -> bool:
        """Whether the dataset has been materialized."""
        return self._is_materialized
    
    def materialize(self, path: str | None = None) -> Dataset:
        """Materialize the dataset by loading all data into memory.
        
        Args:
            path: Optional path to save/load materialized data
        
        Returns:
            self: The materialized dataset
        """
        if self.is_materialized:
            return self
        
        print(f"Materializing dataset with {len(self.indices)} samples...")
        print(f"Reading from: {self.csv_path}")
        
        # Read all data for this split using C engine for better performance
        df = pd.read_csv(self.csv_path,
                        usecols=self.selected_features + ['status'],
                        skiprows=lambda x: x == 0 or (x-1) not in self.indices,
                        on_bad_lines='warn',
                        engine='c',
                        low_memory=False)
        
        print(f"Loaded dataframe with shape: {df.shape}")
        
        # Convert categorical columns to strings and numerical to float32
        for col, stype in self.col_to_stype.items():
            if stype == torch_frame.categorical:
                # Convert categorical columns to integer categories
                df[col] = pd.Categorical(df[col]).codes.astype('int64')  # Use int64 for embedding indices
            else:
                # Convert numerical columns to float32
                df[col] = df[col].astype('float32')
        
        # Initialize base class with the full data
        super().__init__(df, self.col_to_stype, target_col=self.target_col)
        
        # Mark as materialized
        self._is_materialized = True
        
        # Clear DataFrame from memory after initialization
        del df
        gc.collect()
        
        # Move to GPU if available
        if torch.cuda.is_available():
            device = torch.device('cuda')
            self._tensor_frame = self._tensor_frame.to(device, non_blocking=True)
            torch.cuda.empty_cache()
        
        return self
    
    def __len__(self):
        return len(self.indices)
    
    def _load_chunk(self, idx):
        """Load a chunk of data that contains the requested index."""
        # Find which chunk contains this index
        chunk_idx = idx // self.chunk_size
        if chunk_idx >= len(self.chunk_boundaries):
            raise IndexError(f"Index {idx} is out of bounds")
            
        chunk_start, chunk_end = self.chunk_boundaries[chunk_idx]
        chunk_indices = self.indices[chunk_start:chunk_end]
        
        if len(chunk_indices) == 0:
            raise IndexError(f"No indices found for chunk starting at {chunk_start}")
        
        # Read only the required rows using C engine
        df = pd.read_csv(self.csv_path,
                        usecols=self.selected_features + ['status'],
                        skiprows=lambda x: x == 0 or (x-1) not in chunk_indices,
                        on_bad_lines='warn',
                        engine='c',
                        low_memory=False)
        
        print(f"Loaded chunk with shape: {df.shape}")
        
        # Convert categorical columns to integer indices
        for col, stype in self.col_to_stype.items():
            if stype == torch_frame.categorical:
                # Convert to integer categories
                df[col] = pd.Categorical(df[col]).codes.astype('int64')
            else:
                # Ensure numerical columns are float32
                df[col] = df[col].astype('float32')
        
        self.current_chunk = df.dropna()
        self.current_chunk_start = chunk_start
        self.current_chunk_end = chunk_end
        
        if len(self.current_chunk) == 0:
            raise RuntimeError(f"Loaded chunk is empty for indices {chunk_indices}")
    
    def __getitem__(self, idx):
        if isinstance(idx, int):
            if idx < 0:
                idx = len(self) + idx
            if idx >= len(self):
                raise IndexError(f"Index {idx} is out of bounds")
            
            # If materialized, use parent class's getitem
            if self.is_materialized:
                return super().__getitem__(idx)
            
            # Otherwise, load from chunks
            if (self.current_chunk is None or 
                self.current_chunk_start is None or 
                idx < self.current_chunk_start or 
                idx >= self.current_chunk_end):
                self._load_chunk(idx)
            
            # Get the item from the current chunk
            relative_idx = idx - self.current_chunk_start
            if relative_idx >= len(self.current_chunk):
                raise IndexError(f"Relative index {relative_idx} is out of bounds for chunk of size {len(self.current_chunk)}")
            
            try:
                row = self.current_chunk.iloc[relative_idx]
                return row
            except Exception as e:
                print(f"Error accessing row {relative_idx} in chunk of size {len(self.current_chunk)}")
                print(f"Chunk start: {self.current_chunk_start}, Chunk end: {self.current_chunk_end}")
                print(f"Original index: {idx}")
                raise e
        else:
            raise TypeError("Only integer indexing is supported for streaming")