import numpy as np

def compute_simple_median_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="whole_scene"):
    """
    Compute scale factor using a simple median ratio without confidence weighting.
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps (ignored in this version)
        min_conf_thre: (ignored in this version)
        scaling_mode: "whole_scene" (global median) or "per_view" (median per view)
        
    Returns:
        scale_factor: float or list of floats
    """
    ratios = []
    for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
        # Condition: mask > 0 & depths > 0
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0)

        if valid.sum() > 50:
            ratio = known_d[valid] / pred_d[valid]
            median_ratio = np.median(ratio)
            ratios.append(median_ratio)
        else:
            ratios.append(None)

    valid_ratios = [r for r in ratios if r is not None]

    if not valid_ratios:
        print(f"  [Simple Median] Warning: No valid pixels found, using 1.0")
        return 1.0 if scaling_mode == "whole_scene" else [1.0] * len(pred_depths)

    global_median = np.median(valid_ratios)

    if scaling_mode == "whole_scene":
        print(f"  [Simple Median] Scale factors per view: {[f'{r:.4f}' if r is not None else 'N/A' for r in ratios]}")
        print(f"  [Simple Median] Final Scale Factor: {global_median:.4f}")
        return global_median
    else:
        per_view_ratios = [r if r is not None else global_median for r in ratios]
        print(f"  [Simple Median] Per-view scale factors: {[f'{r:.4f}' for r in per_view_ratios]}")
        return per_view_ratios
