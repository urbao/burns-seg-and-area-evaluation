import time
import numpy as np

def calculate_area_by_pixel_count(depth_img, mask, fx, fy, masked_only=False):
    """
    Calculate 2D area using the pixel summation method.
    This calculates the area by summing the physical area of each valid pixel.
    """
    start_time = time.time()
    if masked_only:
        valid_depth = depth_img[mask > 0]
    else:
        valid_depth = depth_img[depth_img > 0]

    # Filter out invalid depth values
    valid_depth = valid_depth[valid_depth > 0]

    if len(valid_depth) == 0:
        return 0.0, 0.0

    # Calculate the area for each pixel: Z^2 / (fx * fy)
    pixel_areas = (valid_depth ** 2) / (fx * fy) * 10000.0

    pixel_area_cm2 = np.sum(pixel_areas)
    end_time = time.time()
    exec_time = end_time - start_time
    
    # Return the total sum of pixel areas
    return pixel_area_cm2, exec_time
