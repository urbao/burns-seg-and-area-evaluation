from .median_scaling import compute_median_scale_factor
from .ra_median_scaling import compute_ra_median_scale_factor
from .lsf_scaling import compute_lsf_scale_factor
from .ra_lsf_scaling import compute_ra_lsf_scale_factor
from .wra_lsf_scaling import compute_wra_lsf_scale_factor

# Dictionary to map version names to their respective functions
RECOVERY_METHODS = {
    "median": compute_median_scale_factor,
    "ra_median": compute_ra_median_scale_factor,
    "lsf": compute_lsf_scale_factor,
    "ra_lsf": compute_ra_lsf_scale_factor,
    "wra_lsf": compute_wra_lsf_scale_factor,
}

def get_recovery_method(method_name):
    if method_name not in RECOVERY_METHODS:
        raise ValueError(f"Unknown metric recovery method: {method_name}. Available: {list(RECOVERY_METHODS.keys())}")
    return RECOVERY_METHODS[method_name]
