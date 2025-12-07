import numpy as np
import open3d as o3d
import cv2

### Apply to the depth raw file (2D)
def bilateral_filter(depth_image, d=5, sigma_color=20, sigma_space=20):
    """
    Apply Bilateral Filter to a 2D depth image.
    This preserves edges while reducing noise, which is crucial for high-quality TSDF fusion.

    Args:
        depth_image (numpy.ndarray): Input depth image (uint16 or float32).
        d (int): Diameter of each pixel neighborhood.
        sigma_color (float): Filter sigma in the color space. 
                             Larger value means farther colors within the pixel neighborhood 
                             will be mixed together.
        sigma_space (float): Filter sigma in the coordinate space.
                             Larger value means pixels farther away will influence each other.

    Returns:
        numpy.ndarray: Filtered depth image.
    """
    if depth_image is None:
        return None

    # OpenCV Bilateral Filter requires float32 for depth images usually
    # If input is uint16 (raw count), convert to float32 temporarily
    original_dtype = depth_image.dtype
    
    if original_dtype != np.float32:
        img_float = depth_image.astype(np.float32)
    else:
        img_float = depth_image

    # Apply filter
    filtered_img = cv2.bilateralFilter(img_float, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    # Convert back if necessary (optional, but keeping consistent type is good)
    if original_dtype == np.uint16:
        return filtered_img.astype(np.uint16)
    
    return filtered_img

### Apply to the Point Cloud (3D)
def centroid_distance_outliers_filter(pcd, percentile=95):
    """
    Remove outliers based on the distance from the centroid of the point cloud.
    Points further than the specified percentile distance will be removed.

    Args:
        pcd (open3d.geometry.PointCloud): The input point cloud.
        percentile (float): The percentile threshold (0-100). Points above this 
                            percentile in distance will be removed.

    Returns:
        open3d.geometry.PointCloud: The filtered point cloud (points and colors preserved).
    """
    if not pcd.has_points():
        return pcd

    # Convert to numpy for calculation (view only, efficient)
    points = np.asarray(pcd.points)
    
    # Calculate centroid
    centroid = np.mean(points, axis=0)
    
    # Calculate Euclidean distance from centroid for each point
    distances = np.linalg.norm(points - centroid, axis=1)
    
    # Determine the threshold distance
    threshold = np.percentile(distances, percentile)
    
    # Get indices of points that are within the threshold
    valid_indices = np.where(distances < threshold)[0]
    
    # Use select_by_index to preserve colors and normals automatically
    pcd_clean = pcd.select_by_index(valid_indices)
    
    return pcd_clean


def statistical_outliers_filter(pcd, k=50, std_ratio=1.0):
    """
    Remove statistical outliers. This removes points that are further away 
    from their neighbors compared to the average for the point cloud.
    (Wraps Open3D's native remove_statistical_outlier).

    Args:
        pcd (open3d.geometry.PointCloud): The input point cloud.
        k (int): Number of neighbors to consider for each point.
        std_ratio (float): Standard deviation ratio. Lower values are more aggressive.
                           (e.g., 1.0 means points > 1 sigma away are removed).

    Returns:
        open3d.geometry.PointCloud: The filtered point cloud.
    """
    if not pcd.has_points():
        return pcd

    # Open3D native method returns (cleaned_pcd, indices)
    # This is much faster than sklearn and automatically handles colors/normals
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=k, std_ratio=std_ratio)
    
    return pcd_clean


def radius_outliers_filter(pcd, nb_points=16, radius=0.05):
    """
    Remove radius outliers. This removes points that have fewer than 'nb_points' 
    neighbors within a given 'radius' sphere.
    (Wraps Open3D's native remove_radius_outlier).
    
    *Note: This effectively replaces simple Gaussian smoothing for noise reduction.*

    Args:
        pcd (open3d.geometry.PointCloud): The input point cloud.
        nb_points (int): The minimum number of points required within the radius.
        radius (float): The radius of the sphere to search.

    Returns:
        open3d.geometry.PointCloud: The filtered point cloud.
    """
    if not pcd.has_points():
        return pcd

    pcd_clean, _ = pcd.remove_radius_outlier(nb_points=nb_points, radius=radius)
    
    return pcd_clean


def DBSCAN_outliers_filter(pcd, eps=0.02, min_points=10):
    """
    Cluster the point cloud using DBSCAN and remove noise (points not belonging to any cluster).
    (Wraps Open3D's native cluster_dbscan).

    Args:
        pcd (open3d.geometry.PointCloud): The input point cloud.
        eps (float): Density parameter that is the distance to neighbors in a cluster.
        min_points (int): Minimum number of points required to form a cluster.

    Returns:
        open3d.geometry.PointCloud: The filtered point cloud (largest clusters kept).
    """
    if not pcd.has_points():
        return pcd

    # Open3D native DBSCAN implementation
    # labels will be -1 for noise, and 0, 1, 2... for clusters
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    
    # Find indices where label is NOT -1 (i.e., not noise)
    valid_indices = np.where(labels != -1)[0]
    
    # Select only the valid points
    pcd_clean = pcd.select_by_index(valid_indices)
    
    return pcd_clean


def voxel_downsampling(pcd, voxel_size):
    """
    Downsample the point cloud using a voxel grid. 
    Points in the same voxel are averaged.
    
    Args:
        pcd (open3d.geometry.PointCloud): Input point cloud.
        voxel_size (float): The size of the voxel (e.g., 0.005 for 5mm).

    Returns:
        open3d.geometry.PointCloud: Downsampled point cloud.
    """
    return pcd.voxel_down_sample(voxel_size)