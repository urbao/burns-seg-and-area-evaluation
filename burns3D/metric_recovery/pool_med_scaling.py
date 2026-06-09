import numpy as np

def compute_pool_med_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global", use_mask=False):
    """
    Case 1: Global Ratio of Medians of pooled depth.
    s = median(D_gt_aggr) / median(D_pred_aggr)
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps (ignored)
        min_conf_thre: (ignored)
        scaling_mode: (ignored - always global for this method)
        use_mask: whether to filter using regional masks
        
    Returns:
        scale_factor: float
    """
    all_pred = []
    all_known = []
    
    for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
        if use_mask:
            valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
        else:
            valid = (pred_d > 0) & (known_d > 0)
            
        if valid.sum() > 50:
            all_pred.append(pred_d[valid])
            all_known.append(known_d[valid])
            
    if all_pred:
        pred_aggr = np.concatenate(all_pred)
        known_aggr = np.concatenate(all_known)
        scale_factor = np.median(known_aggr) / np.median(pred_aggr)
        method_name = "ra_pool_med" if use_mask else "pool_med"
        print(f"  [{method_name}] Final Global Scale Factor: {scale_factor:.4f}")
        return float(scale_factor)
    else:
        method_name = "ra_pool_med" if use_mask else "pool_med"
        print(f"  [{method_name}] Warning: No valid pixels found, using 1.0")
        return 1.0
