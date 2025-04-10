from __future__ import annotations

import torch
from typing import Optional, Callable

from torch_frame.data import Dataset, TensorFrame
from torch_frame.typing import IndexSelectType
from torch_frame.data.tensor_frame import TensorFrame


def collate_tensor_frames(batch):
    """Custom collate function for TensorFrame objects."""
    if not batch:
        return None
    if not isinstance(batch[0], TensorFrame):
        raise TypeError(f"Expected TensorFrame but got {type(batch[0])}")
    
    # Combine all tensor frames in the batch
    combined = TensorFrame.from_frames(batch)
    return combined

class DataLoader(torch.utils.data.DataLoader):
    r"""A data loader which creates mini-batches from a
    :class:`torch_frame.Dataset` or :class:`torch_frame.TensorFrame` object.

    .. code-block:: python

        import torch_frame

        dataset = ...

        loader = torch_frame.data.DataLoader(
            dataset,
            batch_size=512,
            shuffle=True,
        )

    Args:
        dataset (Dataset or TensorFrame): The dataset or tensor frame from
            which to load the data.
        *args (optional): Additional arguments of
            :class:`torch.utils.data.DataLoader`.
        **kwargs (optional): Additional keyword arguments of
            :class:`torch.utils.data.DataLoader`.
    """
    def __init__(
        self,
        tensor_frame,
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = True,
        drop_last: bool = False,
        persistent_workers: bool = False,
        **kwargs
    ):
        # Remove prefetch_factor if num_workers is 0
        if num_workers == 0 and 'prefetch_factor' in kwargs:
            del kwargs['prefetch_factor']

        # Use custom collate function for TensorFrames
        kwargs['collate_fn'] = collate_tensor_frames

        super().__init__(
            dataset=tensor_frame,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
            **kwargs
        )

    def collate_fn(self, index: IndexSelectType) -> TensorFrame:
        try:
            # Get batch and ensure it's on GPU
            batch = self.tensor_frame[index]
            if torch.cuda.is_available() and batch.device.type != 'cuda':
                batch = batch.cuda(non_blocking=self.non_blocking)
            # Ensure contiguous memory layout
            return batch.contiguous()
        except RuntimeError as e:
            if "out of memory" in str(e):
                # Clear cache and retry once
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batch = self.tensor_frame[index]
                if torch.cuda.is_available():
                    batch = batch.cuda(non_blocking=self.non_blocking)
                return batch.contiguous()
            raise e
