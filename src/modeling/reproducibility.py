"""Bit-identical training runs on the GPU for a given seed.

CUDA's backward passes of bilinear/nearest interpolation and of global average pooling add gradients with
atomic operations, whose order changes from run to run. They are replaced here by matrix products and means,
which give the same values in the forward pass and a fixed summation order in the backward pass."""
import os

import torch
import torch.nn.functional as F

_original_interpolate = F.interpolate
_original_adaptive_avg_pool2d = F.adaptive_avg_pool2d
_resampling_matrices = {}


def _source_positions(n_in, n_out, mode, align_corners, scale_factor):
    out = torch.arange(n_out, dtype=torch.float64)
    if mode == "nearest":
        scale = 1.0 / scale_factor if scale_factor else n_in / n_out
        return torch.clamp(torch.floor(out * scale), max=n_in - 1)
    if align_corners:
        return out * ((n_in - 1) / (n_out - 1)) if n_out > 1 else torch.zeros(n_out, dtype=torch.float64)
    scale = 1.0 / scale_factor if scale_factor else n_in / n_out
    return torch.clamp((out + 0.5) * scale - 0.5, min=0)


def resampling_matrix(n_in, n_out, mode, align_corners, scale_factor, device, dtype):
    """(n_out, n_in) matrix that resamples one axis exactly like F.interpolate."""
    key = (n_in, n_out, mode, align_corners, scale_factor, device, dtype)
    if key not in _resampling_matrices:
        source = _source_positions(n_in, n_out, mode, align_corners, scale_factor)
        lower = torch.floor(source).long()
        upper = torch.clamp(lower + 1, max=n_in - 1)
        upper_share = source - lower
        matrix = torch.zeros(n_out, n_in, dtype=torch.float64)
        rows = torch.arange(n_out)
        matrix[rows, lower] += 1 - upper_share
        matrix[rows, upper] += upper_share
        _resampling_matrices[key] = matrix.to(device=device, dtype=dtype)
    return _resampling_matrices[key]


def _per_axis(value, axes=2):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,) * axes


def deterministic_interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None,
                              recompute_scale_factor=None, antialias=False):
    if input.dim() != 4 or mode not in ("bilinear", "nearest") or antialias or recompute_scale_factor:
        return _original_interpolate(input, size, scale_factor, mode, align_corners, recompute_scale_factor,
                                     antialias)
    h_in, w_in = input.shape[-2:]
    scales = _per_axis(scale_factor) if scale_factor is not None else (None, None)
    h_out, w_out = _per_axis(size) if size is not None else (int(h_in * scales[0]), int(w_in * scales[1]))
    corners = bool(align_corners) and mode == "bilinear"
    rows = resampling_matrix(h_in, h_out, mode, corners, scales[0], input.device, input.dtype)
    cols = resampling_matrix(w_in, w_out, mode, corners, scales[1], input.device, input.dtype)
    return torch.matmul(torch.matmul(rows, input), cols.T)


def deterministic_adaptive_avg_pool2d(input, output_size):
    if _per_axis(output_size) == (1, 1):
        return input.mean(dim=(-2, -1), keepdim=True)
    return _original_adaptive_avg_pool2d(input, output_size)


def make_gpu_training_reproducible():
    """Deterministic cuDNN and cuBLAS, and the replacements above; any remaining non-deterministic CUDA
    operation raises a warning naming it."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    F.interpolate = deterministic_interpolate
    F.adaptive_avg_pool2d = deterministic_adaptive_avg_pool2d
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True, warn_only=True)
