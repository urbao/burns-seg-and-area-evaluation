import numpy as np
from .per_img_med_scaling import compute_per_img_med_scale_factor

def compute_global_med_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global", use_mask=False):
    """
    Case 3: Median of Medians global factor.
    s = median(s_1, s_2, ..., s_n) where s_i is from Case 2.
    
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
    # Get per-image ratios
    ratios = compute_per_img_med_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode, use_mask)
    global_scale = float(np.median(ratios))
    
    method_name = "ra_global_med" if use_mask else "global_med"
    print(f"  [{method_name}] Final Global Scale Factor: {global_scale:.4f}")
    return global_scale
