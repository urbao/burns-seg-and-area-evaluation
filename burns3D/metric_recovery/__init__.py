from .median_scaling import compute_median_scale_factor
from .simple_median_scaling import compute_simple_median_scale_factor
from .no_mask_median_scaling import compute_no_mask_median_scale_factor
from .ransac_scaling import compute_ransac_scale_factor
from .weighted_least_squares_scaling import compute_weighted_least_squares_scale_factor
from .linear_regression_scaling import compute_linear_regression_scale_factor

# Dictionary to map version names to their respective functions
RECOVERY_METHODS = {
    "median": compute_median_scale_factor,
    "simple_median": compute_simple_median_scale_factor,
    "no_mask_median": compute_no_mask_median_scale_factor,
    "ransac": compute_ransac_scale_factor,
    "weighted_least_squares": compute_weighted_least_squares_scale_factor,
    "linear_regression": compute_linear_regression_scale_factor,
}

def get_recovery_method(method_name):
    if method_name not in RECOVERY_METHODS:
        raise ValueError(f"Unknown metric recovery method: {method_name}. Available: {list(RECOVERY_METHODS.keys())}")
    return RECOVERY_METHODS[method_name]
