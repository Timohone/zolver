from __future__ import division, print_function
import numpy as np


def detect_peaks(
    x, mph=None, mpd=1, threshold=0, edge="rising", kpsh=False, valley=False, ax=None
):
    x = np.atleast_1d(x).astype("float64")
    if x.size < 3:
        return np.array([], dtype=int)
    if valley:
        x = -x
    
    delta_x = x[1:] - x[:-1]
    
    nan_indices = np.where(np.isnan(x))[0]
    if nan_indices.size:
        x[nan_indices] = np.inf
        delta_x[np.where(np.isnan(delta_x))[0]] = np.inf
    
    no_edge, rising_edge, falling_edge = np.array([[], [], []], dtype=int)
    
    if not edge:
        no_edge = np.where((np.hstack((delta_x, 0)) < 0) & (np.hstack((0, delta_x)) > 0))[0]
    else:
        if edge.lower() in ["rising", "both"]:
            rising_edge = np.where((np.hstack((delta_x, 0)) <= 0) & (np.hstack((0, delta_x)) > 0))[0]
        if edge.lower() in ["falling", "both"]:
            falling_edge = np.where((np.hstack((delta_x, 0)) < 0) & (np.hstack((0, delta_x)) >= 0))[0]
    
    indices = np.unique(np.hstack((no_edge, rising_edge, falling_edge)))
    
    if indices.size and nan_indices.size:
        indices = indices[
            np.in1d(
                indices, np.unique(np.hstack((nan_indices, nan_indices - 1, nan_indices + 1))), invert=True
            )
        ]
    
    if indices.size and indices[0] == 0:
        indices = indices[1:]
    if indices.size and indices[-1] == x.size - 1:
        indices = indices[:-1]
    
    if indices.size and mph is not None:
        indices = indices[x[indices] >= mph]
    
    if indices.size and threshold > 0:
        delta_neighbors = np.min(np.vstack([x[indices] - x[indices - 1], x[indices] - x[indices + 1]]), axis=0)
        indices = np.delete(indices, np.where(delta_neighbors < threshold)[0])
    
    if indices.size and mpd > 1:
        indices = indices[np.argsort(x[indices])][::-1]
        to_delete = np.zeros(indices.size, dtype=bool)
        for i in range(indices.size):
            if not to_delete[i]:
                to_delete = to_delete | (indices >= indices[i] - mpd) & (indices <= indices[i] + mpd) & (
                    x[indices[i]] > x[indices] if kpsh else True
                )
                to_delete[i] = 0
        indices = np.sort(indices[~to_delete])
    
    return indices
