import numpy as np

def compute_lsf_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global"):
    """
    Compute scale factor using Least Squares Fitting (LSF) without region masks or confidence weighting.
    Minimizes: sum( (s * pred_i - known_i)^2 )
    s = sum( pred_i * known_i ) / sum( pred_i^2 )
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (ignored in this version)
        confs: confidence maps (ignored in this version)
        min_conf_thre: (ignored in this version)
        scaling_mode: "global" (global LSF) or "per_view" (LSF per view)
        
    Returns:
        scale_factor: float or list of floats
    """
    def fit_lsf_scale(p, k):
        den = np.sum(p * p)
        if den > 0:
            return np.sum(p * k) / den
        return None

    if scaling_mode == "per_view":
        per_view_ratios = []
        for pred_d, known_d in zip(pred_depths, known_depths):
            valid = (pred_d > 0) & (known_d > 0)
            if valid.sum() > 50:
                per_view_ratios.append(fit_lsf_scale(pred_d[valid], known_d[valid]))
            else:
                per_view_ratios.append(None)
        
        valid_ratios = [r for r in per_view_ratios if r is not None]
        global_median = np.median(valid_ratios) if valid_ratios else 1.0
        final_ratios = [r if r is not None else global_median for r in per_view_ratios]
        print(f"  [LSF Scaling] Per-view scale factors: {[f'{r:.4f}' for r in final_ratios]}")
        return final_ratios

    # Global mode
    numerator = 0.0
    denominator = 0.0
    total_points = 0
    
    for pred_d, known_d in zip(pred_depths, known_depths):
        valid = (pred_d > 0) & (known_d > 0)
        if valid.sum() > 50:
            p = pred_d[valid]
            k = known_d[valid]
            numerator += np.sum(p * k)
            denominator += np.sum(p * p)
            total_points += len(p)

    if denominator > 0:
        scale_factor = numerator / denominator
        print(f"  [LSF Scaling] Processed {total_points} points.")
        print(f"  [LSF Scaling] Final Global Scale Factor: {scale_factor:.4f}")
        return float(scale_factor)
    else:
        print(f"  [LSF Scaling] Warning: No valid pixels found, using 1.0")
        return 1.0
