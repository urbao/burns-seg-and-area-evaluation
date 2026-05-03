import numpy as np

def compute_median_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre):
    """
    Compute scale factor to recover metric scale from predicted depths using median ratio.
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map
        
    Returns:
        scale_factor: float to multiply the 3D model by
    """
    ratios = []
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        # 1. Normalize confidence scores to [0, 1]
        c_min, c_max = conf.min(), conf.max()
        if c_max > c_min:
            norm_conf = (conf - c_min) / (c_max - c_min)
        else:
            norm_conf = np.ones_like(conf)

        # 2. Update Valid Mask
        # Condition: mask > 0 & depths > 0 & normalized confidence > threshold
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (norm_conf > min_conf_thre)

        # 3. Compute ratio for valid samples
        if valid.sum() > 50:
            ratio = known_d[valid] / pred_d[valid]
            median_ratio = np.median(ratio)
            ratios.append(median_ratio)

    if len(ratios) > 0:
        scale_factor = np.median(ratios)
        print(f"  [Median Scaling] High-conf scale factors per view: {[f'{r:.4f}' for r in ratios]}")
        print(f"  [Median Scaling] Final Scale Factor: {scale_factor:.4f}")
        return scale_factor
    else:
        print(f"  [Median Scaling] Warning: No high-confidence pixels found (threshold={min_conf_thre}), using 1.0")
        return 1.0
