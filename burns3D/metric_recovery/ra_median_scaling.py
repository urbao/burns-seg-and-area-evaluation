import numpy as np

def compute_ra_median_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global"):
    """
    Compute scale factor using a simple median ratio with region masks but without confidence weighting.
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps (ignored in this version)
        min_conf_thre: (ignored in this version)
        scaling_mode: "global" (median of all valid pixels) or "per_view" (median per view)
        
    Returns:
        scale_factor: float or list of floats
    """
    if scaling_mode == "per_view":
        per_view_ratios = []
        for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
            valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
            if valid.sum() > 50:
                per_view_ratios.append(np.median(known_d[valid] / pred_d[valid]))
            else:
                per_view_ratios.append(None)
        
        valid_ratios = [r for r in per_view_ratios if r is not None]
        global_median = np.median(valid_ratios) if valid_ratios else 1.0
        final_ratios = [r if r is not None else global_median for r in per_view_ratios]
        print(f"  [RA-Median] Per-view scale factors: {[f'{r:.4f}' for r in final_ratios]}")
        return final_ratios

    # Global mode: Pool all valid pixels from all views
    all_ratios = []
    for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
        if valid.sum() > 50:
            all_ratios.append(known_d[valid] / pred_d[valid])

    if all_ratios:
        global_median = np.median(np.concatenate(all_ratios))
        print(f"  [RA-Median] Final Global Scale Factor: {global_median:.4f}")
        return float(global_median)
    else:
        print(f"  [RA-Median] Warning: No valid pixels found, using 1.0")
        return 1.0
