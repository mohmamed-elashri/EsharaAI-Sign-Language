"""
Geometric feature engineering for 21-point 3D MediaPipe hand landmarks.

Converts raw (21, 3) landmarks into an 88-dimensional translation-, scale-,
and handedness-invariant representation suitable for real-time Arabic/Egyptian
Sign Language classification.
"""

from __future__ import annotations
import numpy as np

# MediaPipe 21-landmark skeleton edges for 2D/3D visualization
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (0, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17),               # Palm arch
]

# 15 joint triplets (a, b, c) for finger curl / bend angles at vertex b
ANGLE_TRIPLETS: list[tuple[int, int, int]] = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),         # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),         # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),   # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # Pinky
]

# 10 key pairwise distances (5 fingertip-to-wrist + 5 inter-fingertip)
DISTANCE_PAIRS: list[tuple[int, int]] = [
    (0, 4), (0, 8), (0, 12), (0, 16), (0, 20),
    (4, 8), (8, 12), (12, 16), (16, 20), (4, 20),
]

FEATURE_DIM = 63 + len(ANGLE_TRIPLETS) + len(DISTANCE_PAIRS)  # 88


def extract_features_batch(
    coords: np.ndarray,
    mirror_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Vectorized feature extraction for a batch of hand landmarks.

    Args:
        coords: Array of shape (N, 21, 3) or (N, 63) or (N, 126).
        mirror_mask: Optional boolean array of shape (N,) — True flips X to
            canonicalize Left hands onto Right-hand coordinates.

    Returns:
        float32 array of shape (N, 88).
    """
    arr = np.asarray(coords, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] >= 63:
            arr = arr[:, :63].reshape(-1, 21, 3)
        else:
            raise ValueError(f"Expected >= 63 landmark values, got {arr.shape[1]}")
    elif arr.ndim != 3 or arr.shape[1:] != (21, 3):
        raise ValueError(f"Expected shape (N, 21, 3), got {arr.shape}")

    # 1. Wrist-centered coordinates
    pts = arr - arr[:, 0:1, :]

    # 2. Optional handedness canonicalization (flip X around wrist)
    if mirror_mask is not None:
        m = np.asarray(mirror_mask, dtype=bool)
        if m.any():
            pts = pts.copy()
            pts[m, :, 0] *= -1.0

    # 3. Palm-scale normalization (distance from wrist 0 to middle MCP 9, fallback to max norm)
    palm = np.linalg.norm(pts[:, 9, :], axis=-1, keepdims=True)
    max_r = np.linalg.norm(pts, axis=-1).max(axis=-1, keepdims=True)
    scale = np.where(palm > 1e-4, palm, np.maximum(max_r, 1e-4))
    pts = pts / scale[:, :, None]

    # 4. 15 finger curl cosines
    angles = np.empty((len(pts), len(ANGLE_TRIPLETS)), dtype=np.float32)
    for idx, (a, b, c) in enumerate(ANGLE_TRIPLETS):
        v1 = pts[:, a, :] - pts[:, b, :]
        v2 = pts[:, c, :] - pts[:, b, :]
        n1 = np.linalg.norm(v1, axis=-1)
        n2 = np.linalg.norm(v2, axis=-1)
        denom = np.maximum(n1 * n2, 1e-6)
        angles[:, idx] = np.clip((v1 * v2).sum(axis=-1) / denom, -1.0, 1.0)

    # 5. 10 pairwise Euclidean distances
    dists = np.empty((len(pts), len(DISTANCE_PAIRS)), dtype=np.float32)
    for idx, (a, b) in enumerate(DISTANCE_PAIRS):
        dists[:, idx] = np.linalg.norm(pts[:, a, :] - pts[:, b, :], axis=-1)

    flat = pts.reshape(len(pts), 63)
    return np.concatenate([flat, angles, dists], axis=1).astype(np.float32, copy=False)


def extract_features_single(
    landmarks: list[list[float]] | list[float] | np.ndarray,
    handedness: str = "Right",
) -> np.ndarray:
    """Extract an 88-dim feature vector for a single 21-point hand."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape == (21, 3):
        batch = arr[None, :, :]
    elif arr.ndim == 1 and arr.size >= 63:
        batch = arr[:63].reshape(1, 21, 3)
    else:
        raise ValueError(f"Expected 21x3 or >=63 floats, got shape {arr.shape}")
    mirror = np.array([str(handedness).strip().lower() == "left"], dtype=bool)
    return extract_features_batch(batch, mirror_mask=mirror)[0]
