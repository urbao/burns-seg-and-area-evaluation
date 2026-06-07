import numpy as np

def compute_wra_lsf_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global"):
    """
    Compute scale factor using Weighted Region-Aware Least Squares Fitting (WRA-LSF).
    Weights are derived from the model's confidence scores, and regional masks are used.
    Minimizes: sum( w_i * (s * pred_i - known_i)^2 )
    s = sum( w_i * pred_i * known_i ) / sum( w_i * pred_i^2 )
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map
        scaling_mode: "global" (global WRA-LSF) or "per_view" (WRA-LSF per view)
        
    Returns:
        scale_factor: float or list of floats
    """
    def fit_wra_lsf_scale(p, k, w):
        den = np.sum(w * p * p)
        if den > 0:
            return np.sum(w * p * k) / den
        return None

    if scaling_mode == "per_view":
        per_view_ratios = []
        for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
            valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
            if valid.sum() > 50:
                per_view_ratios.append(fit_wra_lsf_scale(pred_d[valid], known_d[valid], conf[valid]))
            else:
                per_view_ratios.append(None)
        
        valid_ratios = [r for r in per_view_ratios if r is not None]
        global_median = np.median(valid_ratios) if valid_ratios else 1.0
        final_ratios = [r if r is not None else global_median for r in per_view_ratios]
        print(f"  [WRA-LSF Scaling] Per-view scale factors: {[f'{r:.4f}' for r in final_ratios]}")
        return final_ratios

    # Global mode
    numerator = 0.0
    denominator = 0.0
    total_points = 0
    
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
        if valid.sum() > 50:
            p = pred_d[valid]
            k = known_d[valid]
            w = conf[valid]
            numerator += np.sum(w * p * k)
            denominator += np.sum(w * p * p)
            total_points += len(p)

    if denominator > 0:
        scale_factor = numerator / denominator
        print(f"  [WRA-LSF Scaling] Processed {total_points} points.")
        print(f"  [WRA-LSF Scaling] Final Global Scale Factor: {scale_factor:.4f}")
        return float(scale_factor)
    else:
        print(f"  [WRA-LSF Scaling] Warning: No valid pixels found, using 1.0")
        return 1.0
