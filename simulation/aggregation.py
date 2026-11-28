"""Federated aggregation policies with strict state_dict buffer handling."""

import copy
from typing import Any, Dict, List

import torch


def fedavg_aggregate(client_payloads: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Sample-weighted FedAvg aggregation: w_global = sum((n_k / n) * w_k).

    Buffer & Parameter Policy:
    - Floating-point parameters & buffers (e.g., weights, biases, BatchNorm running_mean/var):
      weighted average using n_k / sum(n_j).
    - Non-floating integer tracking buffers (e.g., BatchNorm num_batches_tracked):
      element-wise maximum across participating clients (never averaged as floats).
    - Homogeneous shape guard: raises ValueError if client state_dicts differ in keys or shapes.
    """
    if not client_payloads:
        raise ValueError("Cannot aggregate zero client payloads.")

    for idx, p in enumerate(client_payloads):
        n_k = int(p["num_samples"])
        if n_k < 0:
            raise ValueError(f"Invalid negative aggregation weight (num_samples={n_k}) on client {idx}.")
    total_samples = sum(int(p["num_samples"]) for p in client_payloads)
    if total_samples <= 0:
        raise ValueError("Total participating sample count must be positive.")

    ref_sd = client_payloads[0]["state_dict"]
    ref_keys = set(ref_sd.keys())
    for idx, p in enumerate(client_payloads):
        sd = p["state_dict"]
        if set(sd.keys()) != ref_keys:
            raise ValueError(f"Client {idx} state_dict keys do not match reference model.")
        for k in ref_keys:
            if sd[k].shape != ref_sd[k].shape:
                raise ValueError(
                    f"Shape mismatch for '{k}' on client {idx}: {sd[k].shape} vs {ref_sd[k].shape}"
                )
            if sd[k].is_floating_point() and not torch.isfinite(sd[k]).all():
                raise ValueError(f"Non-finite (NaN/Inf) parameter tensor '{k}' on client {idx}.")

    global_dict = copy.deepcopy(ref_sd)
    for key in global_dict.keys():
        if global_dict[key].is_floating_point():
            acc = torch.zeros_like(global_dict[key], dtype=torch.float32)
            for p in client_payloads:
                weight = float(p["num_samples"]) / float(total_samples)
                acc += p["state_dict"][key].float() * weight
            global_dict[key] = acc.to(dtype=ref_sd[key].dtype)
        else:
            stacked = torch.stack([p["state_dict"][key] for p in client_payloads])
            global_dict[key] = stacked.max(dim=0).values

    return global_dict
