import numpy as np

def compute_weighted_least_squares_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre):
    """
    Compute scale factor using Weighted Least Squares (WLS).
    Weights are derived from the model's confidence scores.
    
    Minimizes: sum( w_i * (s * pred_i - known_i)^2 )
    s = sum( w_i * pred_i * known_i ) / sum( w_i * pred_i^2 )
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map
        
    Returns:
        scale_factor: float
    """
    numerator = 0.0
    denominator = 0.0
    total_points = 0
    
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        # Normalize confidence to [0, 1]
        c_min, c_max = conf.min(), conf.max()
        norm_conf = (conf - c_min) / (c_max - c_min) if c_max > c_min else np.ones_like(conf)

        # Condition: mask > 0 & depths > 0 & high confidence
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (norm_conf > min_conf_thre)

        if valid.sum() > 50:
            p = pred_d[valid]
            k = known_d[valid]
            w = norm_conf[valid]
            
            numerator += np.sum(w * p * k)
            denominator += np.sum(w * p * p)
            total_points += len(p)

    if denominator > 0:
        scale_factor = numerator / denominator
        print(f"  [WLS Scaling] Processed {total_points} points.")
        print(f"  [WLS Scaling] Final Scale Factor: {scale_factor:.4f}")
        return float(scale_factor)
    else:
        print(f"  [WLS Scaling] Warning: No valid pixels found, using 1.0")
        return 1.0
