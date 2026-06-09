import numpy as np

def compute_lsf_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global", use_mask=False, use_weights=False):
    """
    Least Squares Fitting (LSF) scale factor (scale-only).
    s = sum( w * pred * known ) / sum( w * pred^2 )
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: (ignored)
        scaling_mode: "global" or "per_view"
        use_mask: whether to filter using regional masks
        use_weights: whether to weight using confidence maps
        
    Returns:
        scale_factor: float or list of floats
    """
    def fit_lsf_scale(p, k, w=None):
        if w is not None:
            den = np.sum(w * p * p)
            if den > 0:
                return np.sum(w * p * k) / den
        else:
            den = np.sum(p * p)
            if den > 0:
                return np.sum(p * k) / den
        return None

    if scaling_mode == "per_view":
        per_view_ratios = []
        for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
            if use_mask:
                valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
            else:
                valid = (pred_d > 0) & (known_d > 0)
                
            if valid.sum() > 50:
                w = conf[valid] if use_weights else None
                per_view_ratios.append(fit_lsf_scale(pred_d[valid], known_d[valid], w))
            else:
                per_view_ratios.append(None)
                
        valid_ratios = [r for r in per_view_ratios if r is not None]
        global_median = np.median(valid_ratios) if valid_ratios else 1.0
        final_ratios = [r if r is not None else global_median for r in per_view_ratios]
        
        method_name = "wra_lsf" if use_weights else ("ra_lsf" if use_mask else "lsf")
        print(f"  [{method_name}] Per-view scale factors: {[f'{r:.4f}' for r in final_ratios]}")
        return final_ratios

    # Global mode
    numerator = 0.0
    denominator = 0.0
    total_points = 0
    
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        if use_mask:
            valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
        else:
            valid = (pred_d > 0) & (known_d > 0)
            
        if valid.sum() > 50:
            p = pred_d[valid]
            k = known_d[valid]
            if use_weights:
                w = conf[valid]
                numerator += np.sum(w * p * k)
                denominator += np.sum(w * p * p)
            else:
                numerator += np.sum(p * k)
                denominator += np.sum(p * p)
            total_points += len(p)

    method_name = "wra_lsf" if use_weights else ("ra_lsf" if use_mask else "lsf")
    if denominator > 0:
        scale_factor = numerator / denominator
        print(f"  [{method_name}] Processed {total_points} points.")
        print(f"  [{method_name}] Final Global Scale Factor: {scale_factor:.4f}")
        return float(scale_factor)
    else:
        print(f"  [{method_name}] Warning: No valid pixels found, using 1.0")
        return 1.0
