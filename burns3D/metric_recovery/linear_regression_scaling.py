import numpy as np
from sklearn.linear_model import LinearRegression

def compute_linear_regression_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global"):
    """
    Compute scale factor (alpha) and offset (beta) using standard Linear Regression.
    Fits the model: known_depth = alpha * pred_depth + beta
    
    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map
        scaling_mode: "global" (single fit across all views) or "per_view" (fit per view)
        
    Returns:
        If global:
            (alpha, beta) -> tuple of floats
        If per_view:
            (alphas, betas) -> tuple of lists of floats
    """
    def fit_linear_regression(X, y):
        if len(y) < 50:
            return None
        reg = LinearRegression().fit(X, y)
        alpha = float(reg.coef_[0])
        beta = float(reg.intercept_)
        return alpha, beta

    if scaling_mode == "per_view":
        per_view_params = []
        for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
            valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (conf > min_conf_thre)
            if valid.sum() > 50:
                X = pred_d[valid].reshape(-1, 1)
                y = known_d[valid]
                per_view_params.append(fit_linear_regression(X, y))
            else:
                per_view_params.append(None)
        
        valid_alphas = [p[0] for p in per_view_params if p is not None]
        valid_betas = [p[1] for p in per_view_params if p is not None]
        
        global_alpha = np.median(valid_alphas) if valid_alphas else 1.0
        global_beta = np.median(valid_betas) if valid_betas else 0.0
        
        final_alphas = [p[0] if p is not None else global_alpha for p in per_view_params]
        final_betas = [p[1] if p is not None else global_beta for p in per_view_params]
        
        print(f"  [Linear Regression] Per-view alphas (scale): {[f'{a:.4f}' for a in final_alphas]}")
        print(f"  [Linear Regression] Per-view betas (offset): {[f'{b:.4f}' for b in final_betas]}")
        return final_alphas, final_betas

    # Global mode
    all_pred = []
    all_known = []
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (conf > min_conf_thre)
        if valid.sum() > 50:
            all_pred.append(pred_d[valid])
            all_known.append(known_d[valid])

    if len(all_pred) > 0:
        X = np.concatenate(all_pred).reshape(-1, 1)
        y = np.concatenate(all_known)
        
        reg = LinearRegression().fit(X, y)
        alpha = float(reg.coef_[0])
        beta = float(reg.intercept_)
        
        print(f"  [Linear Regression] Final Global alpha (scale): {alpha:.4f}, beta (offset): {beta:.4f}")
        return alpha, beta
    else:
        print(f"  [Linear Regression] Warning: No valid pixels found, using alpha=1.0, beta=0.0")
        return 1.0, 0.0
