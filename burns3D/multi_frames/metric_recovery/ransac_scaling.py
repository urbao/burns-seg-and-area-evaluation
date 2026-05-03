import numpy as np
from sklearn.linear_model import RANSACRegressor

def compute_ransac_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre):
    """
    Compute scale factor using RANSAC for robustness against outliers in depth maps.
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map
        
    Returns:
        scale_factor: float
    """
    all_pred = []
    all_known = []
    
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        # Normalize confidence
        c_min, c_max = conf.min(), conf.max()
        norm_conf = (conf - c_min) / (c_max - c_min) if c_max > c_min else np.ones_like(conf)

        # Condition: mask > 0 & depths > 0 & high confidence
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (norm_conf > min_conf_thre)

        if valid.sum() > 50:
            all_pred.append(pred_d[valid])
            all_known.append(known_d[valid])

    if len(all_pred) > 0:
        X = np.concatenate(all_pred).reshape(-1, 1)
        y = np.concatenate(all_known)
        
        # Fit RANSAC (forcing intercept to 0 as it's a scale factor)
        # We can't easily force intercept to 0 with RANSACRegressor directly 
        # but we can use a simple RANSAC on the ratios or fit X*s = y.
        # Alternatively, use median of RANSAC-filtered ratios.
        
        ransac = RANSACRegressor(residual_threshold=np.median(y)*0.05) # 5% tolerance
        ransac.fit(X, y)
        
        inlier_mask = ransac.inlier_mask_
        scale_factor = np.median(y[inlier_mask] / X[inlier_mask].flatten())
        
        print(f"  [RANSAC Scaling] Inliers: {inlier_mask.sum()}/{len(y)} ({100*inlier_mask.mean():.1f}%)")
        print(f"  [RANSAC Scaling] Final Scale Factor: {scale_factor:.4f}")
        return scale_factor
    else:
        print(f"  [RANSAC Scaling] Warning: No valid pixels found, using 1.0")
        return 1.0
