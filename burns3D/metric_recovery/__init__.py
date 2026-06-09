from .pool_med_scaling import compute_pool_med_scale_factor
from .per_img_med_scaling import compute_per_img_med_scale_factor
from .global_med_scaling import compute_global_med_scale_factor
from .lsf_scaling import compute_lsf_scale_factor
from .lsfs_scaling import compute_lsfs_scale_factor

# Dictionary to map version names to their respective functions
RECOVERY_METHODS = {
    # 1. Median Methods
    "pool_med": lambda *args, **kwargs: compute_pool_med_scale_factor(*args, use_mask=False, **kwargs),
    "ra_pool_med": lambda *args, **kwargs: compute_pool_med_scale_factor(*args, use_mask=True, **kwargs),
    "per_img_med": lambda *args, **kwargs: compute_per_img_med_scale_factor(*args, use_mask=False, **kwargs),
    "ra_per_img_med": lambda *args, **kwargs: compute_per_img_med_scale_factor(*args, use_mask=True, **kwargs),
    "global_med": lambda *args, **kwargs: compute_global_med_scale_factor(*args, use_mask=False, **kwargs),
    "ra_global_med": lambda *args, **kwargs: compute_global_med_scale_factor(*args, use_mask=True, **kwargs),
    
    # 2. Least-Squares Scale-only Methods
    "lsf": lambda *args, **kwargs: compute_lsf_scale_factor(*args, use_mask=False, use_weights=False, **kwargs),
    "ra_lsf": lambda *args, **kwargs: compute_lsf_scale_factor(*args, use_mask=True, use_weights=False, **kwargs),
    "wra_lsf": lambda *args, **kwargs: compute_lsf_scale_factor(*args, use_mask=True, use_weights=True, **kwargs),
    
    # 3. Least-Squares Scale + Shift Methods
    "lsfs": lambda *args, **kwargs: compute_lsfs_scale_factor(*args, use_mask=False, use_weights=False, **kwargs),
    "ra_lsfs": lambda *args, **kwargs: compute_lsfs_scale_factor(*args, use_mask=True, use_weights=False, **kwargs),
    "wra_lsfs": lambda *args, **kwargs: compute_lsfs_scale_factor(*args, use_mask=True, use_weights=True, **kwargs),
}

def get_recovery_method(method_name):
    if method_name not in RECOVERY_METHODS:
        raise ValueError(f"Unknown metric recovery method: {method_name}. Available: {list(RECOVERY_METHODS.keys())}")
    return RECOVERY_METHODS[method_name]
