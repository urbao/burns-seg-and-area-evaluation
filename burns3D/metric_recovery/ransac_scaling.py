import numpy as np
from sklearn.linear_model import RANSACRegressor

def compute_ransac_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global"):
    """
    Compute scale factor using RANSAC for robustness against outliers in depth maps.
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map
        scaling_mode: "global" (global RANSAC) or "per_view" (RANSAC per view)
        
    Returns:
        scale_factor: float or list of floats
    """
    def fit_ransac_scale(X, y):
        if len(y) < 50: return None
        ransac = RANSACRegressor(residual_threshold=np.median(y)*0.05) # 5% tolerance
        ransac.fit(X, y)
        inlier_mask = ransac.inlier_mask_
        if inlier_mask.sum() < 10: return np.median(y / X.flatten())
        return np.median(y[inlier_mask] / X[inlier_mask].flatten())

    if scaling_mode == "per_view":
        per_view_ratios = []
        for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
            valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (conf > min_conf_thre)
            if valid.sum() > 50:
                X = pred_d[valid].reshape(-1, 1)
                y = known_d[valid]
                per_view_ratios.append(fit_ransac_scale(X, y))
            else:
                per_view_ratios.append(None)
        
        valid_ratios = [r for r in per_view_ratios if r is not None]
        global_median = np.median(valid_ratios) if valid_ratios else 1.0
        final_ratios = [r if r is not None else global_median for r in per_view_ratios]
        print(f"  [RANSAC Scaling] Per-view scale factors: {[f'{r:.4f}' for r in final_ratios]}")
        return final_ratios

    # Global mode: Pool all valid pixels from all views
    all_pred = []
    all_known = []
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (conf > min_conf_thre)
        if valid.sum() > 50:
            all_pred.append(pred_d[valid])
            all_known.append(known_d[valid])

    if len(all_pred) > 0:
        X = np.concatenate(all_pred).reshape(-1, 1)
        y = np.concatenate(all_known)
        
        ransac = RANSACRegressor(residual_threshold=np.median(y)*0.05)
        ransac.fit(X, y)
        inlier_mask = ransac.inlier_mask_
        scale_factor = np.median(y[inlier_mask] / X[inlier_mask].flatten())
        
        print(f"  [RANSAC Scaling] Inliers: {inlier_mask.sum()}/{len(y)} ({100*inlier_mask.mean():.1f}%)")
        print(f"  [RANSAC Scaling] Final Global Scale Factor: {scale_factor:.4f}")
        return float(scale_factor)
    else:
        print(f"  [RANSAC Scaling] Warning: No valid pixels found, using 1.0")
        return 1.0
