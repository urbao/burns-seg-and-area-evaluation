import numpy as np

def compute_median_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="whole_scene"):
    """
    Compute scale factor to recover metric scale from predicted depths using median ratio.
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map
        scaling_mode: "whole_scene" (global median) or "per_view" (median per view)
        
    Returns:
        scale_factor: float or list of floats
    """
    ratios = []
    for i, (pred_d, known_d, mask, conf) in enumerate(zip(pred_depths, known_depths, masks, confs)):
        # Condition: mask > 0 & depths > 0 & confidence > threshold
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (conf > min_conf_thre)

        # 3. Compute ratio for valid samples
        if valid.sum() > 50:
            ratio = known_d[valid] / pred_d[valid]
            median_ratio = np.median(ratio)
            ratios.append(median_ratio)
        else:
            ratios.append(None)

    # Filter out None values for global calculation
    valid_ratios = [r for r in ratios if r is not None]

    if not valid_ratios:
        print(f"  [Median Scaling] Warning: No high-confidence pixels found (threshold={min_conf_thre}), using 1.0")
        return 1.0 if scaling_mode == "whole_scene" else [1.0] * len(pred_depths)

    global_median = np.median(valid_ratios)

    if scaling_mode == "whole_scene":
        print(f"  [Median Scaling] High-conf scale factors per view: {[f'{r:.4f}' if r is not None else 'N/A' for r in ratios]}")
        print(f"  [Median Scaling] Final Scale Factor: {global_median:.4f}")
        return global_median
    else:
        # For per_view, fill Nones with the global median
        per_view_ratios = [r if r is not None else global_median for r in ratios]
        print(f"  [Median Scaling] Per-view scale factors: {[f'{r:.4f}' for r in per_view_ratios]}")
        return per_view_ratios
