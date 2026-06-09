import numpy as np

def compute_lsfs_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global", use_mask=False, use_weights=False):
    """
    Least Squares Fitting with Shift (LSFS) scale factor (s) and shift (t).
    D_gt = s * D_pred + t
    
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
        If global:
            s, t: tuple of floats (scale_factor, shift)
        If per_view:
            s_list, t_list: tuple of lists (list of scale factors, list of shifts)
    """
    def fit_lsfs_scale(p, k, w=None):
        if w is not None:
            # Weighted least squares with shift
            sum_w = np.sum(w)
            sum_wp = np.sum(w * p)
            sum_wk = np.sum(w * k)
            sum_wpp = np.sum(w * p * p)
            sum_wpk = np.sum(w * p * k)
            
            det = sum_w * sum_wpp - sum_wp * sum_wp
            if np.abs(det) > 1e-8:
                s = (sum_w * sum_wpk - sum_wp * sum_wk) / det
                t = (sum_wpp * sum_wk - sum_wp * sum_wpk) / det
                return s, t
        else:
            # Unweighted least squares with shift
            n = len(p)
            sum_p = np.sum(p)
            sum_k = np.sum(k)
            sum_pp = np.sum(p * p)
            sum_pk = np.sum(p * k)
            
            det = n * sum_pp - sum_p * sum_p
            if np.abs(det) > 1e-8:
                s = (n * sum_pk - sum_p * sum_k) / det
                t = (sum_pp * sum_k - sum_p * sum_pk) / det
                return s, t
        return 1.0, 0.0

    method_name = "wra_lsfs" if use_weights else ("ra_lsfs" if use_mask else "lsfs")

    if scaling_mode == "per_view":
        s_list = []
        t_list = []
        for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
            if use_mask:
                valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
            else:
                valid = (pred_d > 0) & (known_d > 0)
                
            if valid.sum() > 50:
                w = conf[valid] if use_weights else None
                s_val, t_val = fit_lsfs_scale(pred_d[valid], known_d[valid], w)
                s_list.append(s_val)
                t_list.append(t_val)
            else:
                s_list.append(None)
                t_list.append(None)
                
        # Handle None values using median of valid ones
        valid_s = [s for s in s_list if s is not None]
        valid_t = [t for t in t_list if t is not None]
        fallback_s = np.median(valid_s) if valid_s else 1.0
        fallback_t = np.median(valid_t) if valid_t else 0.0
        
        final_s = [s if s is not None else fallback_s for s in s_list]
        final_t = [t if t is not None else fallback_t for t in t_list]
        
        print(f"  [{method_name}] Per-view scale: {[f'{s:.4f}' for s in final_s]}, shift: {[f'{t:.4f}' for t in final_t]}")
        return final_s, final_t

    # Global mode: fit one global s and t
    if use_weights:
        sum_w = 0.0
        sum_wp = 0.0
        sum_wk = 0.0
        sum_wpp = 0.0
        sum_wpk = 0.0
        total_points = 0
        
        for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
            if use_mask:
                valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
            else:
                valid = (pred_d > 0) & (known_d > 0)
                
            if valid.sum() > 50:
                p = pred_d[valid]
                k = known_d[valid]
                w = conf[valid]
                sum_w += np.sum(w)
                sum_wp += np.sum(w * p)
                sum_wk += np.sum(w * k)
                sum_wpp += np.sum(w * p * p)
                sum_wpk += np.sum(w * p * k)
                total_points += len(p)
                
        det = sum_w * sum_wpp - sum_wp * sum_wp
        if np.abs(det) > 1e-8:
            s_global = (sum_w * sum_wpk - sum_wp * sum_wk) / det
            t_global = (sum_wpp * sum_wk - sum_wp * sum_wpk) / det
            print(f"  [{method_name}] Processed {total_points} points.")
            print(f"  [{method_name}] Final Global Scale Factor: {s_global:.4f}, Shift: {t_global:.4f}")
            return float(s_global), float(t_global)
    else:
        n = 0
        sum_p = 0.0
        sum_k = 0.0
        sum_pp = 0.0
        sum_pk = 0.0
        
        for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
            if use_mask:
                valid = (mask > 0) & (pred_d > 0) & (known_d > 0)
            else:
                valid = (pred_d > 0) & (known_d > 0)
                
            if valid.sum() > 50:
                p = pred_d[valid]
                k = known_d[valid]
                n += len(p)
                sum_p += np.sum(p)
                sum_k += np.sum(k)
                sum_pp += np.sum(p * p)
                sum_pk += np.sum(p * k)
                
        det = n * sum_pp - sum_p * sum_p
        if np.abs(det) > 1e-8:
            s_global = (n * sum_pk - sum_p * sum_k) / det
            t_global = (sum_pp * sum_k - sum_p * sum_pk) / det
            print(f"  [{method_name}] Processed {n} points.")
            print(f"  [{method_name}] Final Global Scale Factor: {s_global:.4f}, Shift: {t_global:.4f}")
            return float(s_global), float(t_global)

    print(f"  [{method_name}] Warning: Fitting failed, using s=1.0, t=0.0")
    return 1.0, 0.0
