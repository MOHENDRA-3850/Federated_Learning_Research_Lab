"""Numerically stable scientific matrix computations with validity masks and metadata.

Explicitly distinguishes five distinct mathematical concepts:
1. Linear CKA (Centered Kernel Alignment): invariant to orthogonal transforms and isotropic scaling.
2. Feature Correlation (Pearson): centered, variance-normalized covariance across samples/features.
3. Cosine Similarity: L2-normalized inner product of representation vectors (uncentered vs centered).
4. Cross-Correlation (FCCM-style): normalized cross-covariance between two representation matrices.
5. Instance Similarity: pairwise sample-to-sample similarity within a batch (diagonal excluded).

Constant features and zero-norm vectors are NEVER silently replaced with 0.0; instead,
undefined entries are set to NaN in the raw matrix and tracked in `validity_masks` and `metadata`.
"""

from typing import Any, Dict, Tuple
import numpy as np


EPS = 1e-12


def _check_finite(arr: np.ndarray, name: str) -> Dict[str, int]:
    """Detect NaN and Inf values in an input array."""
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    if nan_count > 0 or inf_count > 0:
        raise ValueError(f"Input '{name}' contains non-finite values (nan={nan_count}, inf={inf_count}).")
    return {"nan_count": nan_count, "inf_count": inf_count}


def linear_cka(X: np.ndarray, Y: np.ndarray, eps: float = EPS) -> float:
    """Compute Linear CKA between two (N, D) feature matrices. Returns NaN if either has zero variance."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    _check_finite(X, "X")
    _check_finite(Y, "Y")
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError(f"Linear CKA requires (N, D1) and (N, D2) with matching N; got {X.shape} and {Y.shape}.")

    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    hsic_xx = float(np.linalg.norm(Xc.T @ Xc, ord="fro") ** 2)
    hsic_yy = float(np.linalg.norm(Yc.T @ Yc, ord="fro") ** 2)
    denom = float(np.sqrt(hsic_xx * hsic_yy))
    if denom <= eps:
        return float("nan")
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def linear_cka_matrix(client_feats: np.ndarray, eps: float = EPS) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute (K, K) Linear CKA matrix with validity mask and metadata."""
    feats = np.asarray(client_feats, dtype=np.float64)
    _check_finite(feats, "client_feats")
    K, N, D = feats.shape
    mat = np.full((K, K), np.nan, dtype=np.float64)
    valid = np.zeros((K, K), dtype=bool)
    for i in range(K):
        for j in range(i, K):
            val = linear_cka(feats[i], feats[j], eps=eps)
            if np.isfinite(val):
                mat[i, j] = mat[j, i] = val
                valid[i, j] = valid[j, i] = True
    meta = {
        "name": "client_linear_cka",
        "shape": [K, K],
        "num_samples": N,
        "feature_dim": D,
        "normalization": "HSIC(X,Y) / sqrt(HSIC(X,X) * HSIC(Y,Y))",
        "interpretation": "Representation similarity invariant to orthogonal transforms and isotropic scaling; 1.0 on valid diagonal.",
        "undefined_count": int((~valid).sum()),
        "value_range": [float(np.nanmin(mat)), float(np.nanmax(mat))] if np.any(valid) else [None, None],
    }
    return mat, valid, meta


def pearson_correlation_matrix(matrix: np.ndarray, eps: float = EPS) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute row-wise Pearson correlation (R, R) without silently zeroing constant rows."""
    arr = np.asarray(matrix, dtype=np.float64)
    _check_finite(arr, "pearson_input")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    R, M = arr.shape
    centered = arr - arr.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.sum(centered ** 2, axis=1, keepdims=True))
    const_mask = (norms[:, 0] <= eps)

    corr = np.full((R, R), np.nan, dtype=np.float64)
    valid = np.outer(~const_mask, ~const_mask)
    active = ~const_mask
    if np.any(active):
        normed = centered[active] / norms[active]
        sub_corr = np.clip(normed @ normed.T, -1.0, 1.0)
        np.fill_diagonal(sub_corr, 1.0)
        idx = np.where(active)[0]
        corr[np.ix_(idx, idx)] = sub_corr

    meta = {
        "shape": [R, R],
        "observations": M,
        "normalization": "zero-mean, unit-L2-norm per row (Pearson r)",
        "constant_rows": np.where(const_mask)[0].tolist(),
        "undefined_count": int((~valid).sum()),
        "value_range": [float(np.nanmin(corr)), float(np.nanmax(corr))] if np.any(valid) else [None, None],
    }
    return corr, valid, meta


def cosine_similarity_matrix(vectors: np.ndarray, eps: float = EPS) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute pairwise cosine similarity (K, K) with explicit zero-vector handling."""
    arr = np.asarray(vectors, dtype=np.float64)
    _check_finite(arr, "cosine_input")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    K, D = arr.shape
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    zero_mask = (norms[:, 0] <= eps)

    sim = np.full((K, K), np.nan, dtype=np.float64)
    valid = np.outer(~zero_mask, ~zero_mask)
    active = ~zero_mask
    if np.any(active):
        normed = arr[active] / norms[active]
        sub_sim = np.clip(normed @ normed.T, -1.0, 1.0)
        np.fill_diagonal(sub_sim, 1.0)
        idx = np.where(active)[0]
        sim[np.ix_(idx, idx)] = sub_sim

    meta = {
        "shape": [K, K],
        "feature_dim": D,
        "normalization": "L2-normalized inner product",
        "zero_vectors": np.where(zero_mask)[0].tolist(),
        "undefined_count": int((~valid).sum()),
        "value_range": [float(np.nanmin(sim)), float(np.nanmax(sim))] if np.any(valid) else [None, None],
    }
    return sim, valid, meta


def cross_correlation_matrix(X: np.ndarray, Y: np.ndarray, eps: float = EPS) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute column-wise normalized cross-correlation (D, D) between two (N, D) matrices."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    _check_finite(X, "X")
    _check_finite(Y, "Y")
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError(f"Cross-correlation requires matching 2D shapes, got {X.shape} and {Y.shape}.")
    N, D = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    sx = np.sqrt(np.sum(Xc ** 2, axis=0))
    sy = np.sqrt(np.sum(Yc ** 2, axis=0))
    valid_x = sx > eps
    valid_y = sy > eps
    valid = np.outer(valid_x, valid_y)

    mat = np.full((D, D), np.nan, dtype=np.float64)
    if np.any(valid_x) and np.any(valid_y):
        Xn = Xc[:, valid_x] / sx[valid_x]
        Yn = Yc[:, valid_y] / sy[valid_y]
        mat[np.ix_(np.where(valid_x)[0], np.where(valid_y)[0])] = np.clip(Xn.T @ Yn, -1.0, 1.0)

    meta = {
        "shape": [D, D],
        "num_samples": N,
        "normalization": "column-centered L2-normalized cross-covariance",
        "undefined_count": int((~valid).sum()),
        "value_range": [float(np.nanmin(mat)), float(np.nanmax(mat))] if np.any(valid) else [None, None],
    }
    return mat, valid, meta


def instance_similarity_matrix(features: np.ndarray, temperature: float = 1.0, eps: float = EPS) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute sample-to-sample cosine similarity (N, N) with diagonal masked out."""
    arr = np.asarray(features, dtype=np.float64)
    _check_finite(arr, "instance_features")
    sim, valid, meta = cosine_similarity_matrix(arr, eps=eps)
    N = arr.shape[0]
    if temperature != 1.0:
        sim = sim / float(temperature)
    np.fill_diagonal(valid, False)
    np.fill_diagonal(sim, np.nan)
    meta["interpretation"] = "Pairwise instance-to-instance similarity (diagonal excluded)."
    meta["undefined_count"] = int((~valid).sum())
    return sim, valid, meta


def compute_scientific_matrices(client_feats: np.ndarray) -> Dict[str, Any]:
    """Compute all client representation matrices with validity masks and metadata.

    Parameters
    ----------
    client_feats : np.ndarray of shape (K, N, D)
        Latent representations extracted on a shared probe dataset across K clients.
    """
    feats = np.asarray(client_feats, dtype=np.float64)
    _check_finite(feats, "client_feats")
    if feats.ndim != 3:
        raise ValueError(f"Expected 3D client_feats (K, N, D), got {feats.shape}")
    K, N, D = feats.shape

    cka_mat, cka_valid, cka_meta = linear_cka_matrix(feats)

    centered = feats - feats.mean(axis=1, keepdims=True)
    corr_mat, corr_valid, corr_meta = pearson_correlation_matrix(centered.reshape(K, -1))
    corr_meta["name"] = "client_feature_correlation"
    corr_meta["interpretation"] = "Pearson correlation of flattened sample-centered representations across clients."

    # Uncentered client mean vectors avoid the -1/(K-1) global-centering artifact
    client_means = feats.mean(axis=1)
    cos_mat, cos_valid, cos_meta = cosine_similarity_matrix(client_means)
    cos_meta["name"] = "client_cosine_similarity"
    cos_meta["interpretation"] = "Cosine similarity of uncentered client mean representations (avoids -1/(K-1) centering artifact)."

    sub_d = min(32, D)
    mean_sample_feats = centered.mean(axis=0)[:, :sub_d].T  # (sub_d, N)
    fdim_mat, fdim_valid, fdim_meta = pearson_correlation_matrix(mean_sample_feats)
    fdim_meta["name"] = "feature_dimension_correlation"
    fdim_meta["interpretation"] = "Pearson correlation between latent feature dimensions; constant/dead dimensions are masked NaN."

    return {
        "matrices": {
            "client_linear_cka": cka_mat,
            "client_feature_correlation": corr_mat,
            "client_cosine_similarity": cos_mat,
            "feature_dimension_correlation": fdim_mat,
        },
        "validity_masks": {
            "client_linear_cka": cka_valid,
            "client_feature_correlation": corr_valid,
            "client_cosine_similarity": cos_valid,
            "feature_dimension_correlation": fdim_valid,
        },
        "metadata": {
            "client_linear_cka": cka_meta,
            "client_feature_correlation": corr_meta,
            "client_cosine_similarity": cos_meta,
            "feature_dimension_correlation": fdim_meta,
        },
    }
