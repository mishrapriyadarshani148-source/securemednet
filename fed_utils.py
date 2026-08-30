"""
fed_utils.py
-------------
Federated Averaging (FedAvg) utilities for PyTorch models.

The central server only ever handles model *weights* (state_dicts),
never raw hospital data.
"""

import copy
import torch


def get_weights(model):
    """Return a deep copy of a model's state_dict (its weights)."""
    return copy.deepcopy(model.state_dict())


def set_weights(model, state_dict):
    """Load a state_dict (weights) into a model."""
    model.load_state_dict(copy.deepcopy(state_dict))


def federated_average(state_dicts, sample_counts):
    """Weighted average of multiple hospitals' model weights (FedAvg).

    Args:
        state_dicts: list of state_dict objects, one per hospital
        sample_counts: list of ints, number of local training samples
            each hospital used (more data -> more influence on the
            averaged global model, matching the standard FedAvg rule)

    Returns:
        a new averaged state_dict
    """
    total_samples = sum(sample_counts)
    avg_state = copy.deepcopy(state_dicts[0])

    for key in avg_state.keys():
        avg_state[key] = torch.zeros_like(avg_state[key], dtype=torch.float32)

    for state_dict, n_samples in zip(state_dicts, sample_counts):
        weight = n_samples / total_samples
        for key in avg_state.keys():
            avg_state[key] += state_dict[key].to(torch.float32) * weight

    # Cast back to original dtypes (e.g. some buffers like BatchNorm's
    # num_batches_tracked are integer tensors)
    original_dtypes = {k: v.dtype for k, v in state_dicts[0].items()}
    for key in avg_state.keys():
        avg_state[key] = avg_state[key].to(original_dtypes[key])

    return avg_state
