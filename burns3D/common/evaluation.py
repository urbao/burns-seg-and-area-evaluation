import numpy as np

def compute_depth_metrics(depth_recover, depth_gt, mask=None):
    """
    Compute standard depth evaluation metrics between the recovered/predicted depth
    and ground truth (gt) depth maps:
    - Abs Rel: Absolute Relative Error
    - RMSE: Root Mean Squared Error
    - delta < 1.25: Percentage of pixels where max(y_gt/y_pred, y_pred/y_gt) < 1.25
    - delta < 1.25^2: Percentage of pixels where max(y_gt/y_pred, y_pred/y_gt) < 1.25^2
    - delta < 1.25^3: Percentage of pixels where max(y_gt/y_pred, y_pred/y_gt) < 1.25^3

    Args:
        depth_recover (np.ndarray): Recovered depth map (H, W) or flattened array.
        depth_gt (np.ndarray): Ground truth depth map (H, W) or flattened array.
        mask (np.ndarray, optional): Boolean validity mask (H, W) or flattened array.
                                     Only pixels where mask is True are evaluated.

    Returns:
        dict: A dictionary containing the computed metrics.
    """
    # Flatten arrays
    depth_recover = np.asarray(depth_recover).flatten()
    depth_gt = np.asarray(depth_gt).flatten()

    # Determine valid pixels (depths must be strictly positive)
    valid = (depth_recover > 0) & (depth_gt > 0)
    if mask is not None:
        valid = valid & np.asarray(mask).flatten()

    if not np.any(valid):
        return {
            "abs_rel": 0.0,
            "rmse": 0.0,
            "delta_1": 0.0,
            "delta_2": 0.0,
            "delta_3": 0.0,
        }

    y_pred = depth_recover[valid]
    y_true = depth_gt[valid]

    # 1. Absolute Relative Error (Abs Rel)
    abs_rel = np.mean(np.abs(y_true - y_pred) / y_true)

    # 2. Root Mean Squared Error (RMSE)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # 3. Threshold Metrics (delta)
    ratios = np.maximum(y_true / y_pred, y_pred / y_true)

    delta_1 = np.mean(ratios < 1.25)
    delta_2 = np.mean(ratios < (1.25 ** 2))
    delta_3 = np.mean(ratios < (1.25 ** 3))

    return {
        "abs_rel": float(abs_rel),
        "rmse": float(rmse),
        "delta_1": float(delta_1),
        "delta_2": float(delta_2),
        "delta_3": float(delta_3),
    }
