import numpy as np

def compute_simple_median_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre):
    """
    Compute scale factor using a simple median ratio without confidence weighting.
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps (ignored in this version)
        min_conf_thre: (ignored in this version)
        
    Returns:
        scale_factor: float
    """
    ratios = []
    for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
        # Condition: mask > 0 & depths > 0
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0)

        if valid.sum() > 50:
            ratio = known_d[valid] / pred_d[valid]
            median_ratio = np.median(ratio)
            ratios.append(median_ratio)

    if len(ratios) > 0:
        scale_factor = np.median(ratios)
        print(f"  [Simple Median] Scale factors per view: {[f'{r:.4f}' for r in ratios]}")
        print(f"  [Simple Median] Final Scale Factor: {scale_factor:.4f}")
        return scale_factor
    else:
        print(f"  [Simple Median] Warning: No valid pixels found, using 1.0")
        return 1.0
