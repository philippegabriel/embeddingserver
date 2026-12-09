"""AWS Neuron native sequence bucketing, scripted and bundled at compilation."""

import torch

BATCH_SIZE = 4
SEQUENCE_LENGTHS = [384, 1024]


def sequence_bucket(inputs: list[torch.Tensor], pad_id: int) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Pad IDs and masks to the smallest compiled shape; reject unsupported inputs."""
    if len(inputs) != 2:
        raise ValueError('Expected input IDs and an attention mask')
    ids, mask = inputs
    if ids.dim() != 2 or mask.dim() != 2 or ids.size() != mask.size():
        raise ValueError('Expected matching rank-two IDs and masks')
    length = ids.size(1)
    if ids.size(0) != 4 or length < 1 or length > 1024:
        raise ValueError('Expected batch 4 and sequence length 1 to 1024')
    # Constants live in the scripted function so the saved artifact is self-contained.
    buckets = [384, 1024]
    for index, size in enumerate(buckets):
        if length <= size:
            padding = size - length
            padded_ids = torch.cat([ids, torch.full((4, padding), pad_id, dtype=ids.dtype)], dim=1)
            padded_mask = torch.cat([mask, torch.zeros((4, padding), dtype=mask.dtype)], dim=1)
            return [padded_ids, padded_mask], torch.tensor([index])
    raise ValueError('No compiled bucket fits the sequence')


def get_bucket_kernel() -> torch.jit.ScriptFunction:
    """Return the scripted selection kernel required by BucketModelConfig."""
    return torch.jit.script(sequence_bucket)
