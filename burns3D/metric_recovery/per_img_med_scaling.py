import numpy as np

def compute_per_img_med_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global", use_mask=False):
    """
    Case 2: Ratio of Medians per-image.
    s_i = median(D_i_gt) / median(D_i_pred)
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps (ignored)
        min_conf_thre: (ignored)
        scaling_mode: (ignored - always per-view for this method)
        use_mask: whether to filter using regional masks
        
    Returns:
        scale_factors: list of floats
    """
    per_image_ratios = []
    for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
        if use_mask:
            valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
        else:
            valid = (pred_d > 0) & (known_d > 0)
            
        if valid.sum() > 50:
            ratio = np.median(known_d[valid]) / np.median(pred_d[valid])
            per_image_ratios.append(ratio)
        else:
            per_image_ratios.append(None)
            
    # Fill in None values with the median of valid ratios (if any), else 1.0
    valid_ratios = [r for r in per_image_ratios if r is not None]
    fallback_median = np.median(valid_ratios) if valid_ratios else 1.0
    final_ratios = [r if r is not None else fallback_median for r in per_image_ratios]
    
    method_name = "ra_per_img_med" if use_mask else "per_img_med"
    print(f"  [{method_name}] Per-image scale factors: {[f'{r:.4f}' for r in final_ratios]}")
    return final_ratios
