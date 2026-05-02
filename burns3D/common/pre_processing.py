import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
import cv2

def centroid_distance_outliers_filter(points, percentile=95):
    """
    removing outliers(percentile of distance from current point to center mass of point clouds) in a 3D point cloud
    """
    centroid = np.mean(points, axis=0)
    distances = np.linalg.norm(points - centroid, axis=1)
    return points[distances < np.percentile(distances, percentile)]


def statistical_outliers_filter(points=None, colors=None, k=50, alpha=1.0, 
                                depth_map=None, fx=None, fy=None, cx=None, cy=None):
    """
    Removes outliers based on the distance to k-nearest neighbors.
    Accepts either a 3D point cloud OR a 2D depth map.
    
    If depth_map is provided, it converts it to a point cloud, filters it,
    and then reconstructs the depth map.
    """
    # Case 1: Input is a depth map
    if depth_map is not None:
        if fx is None or fy is None or cx is None or cy is None:
            raise ValueError("Intrinsics (fx, fy, cx, cy) must be provided for depth map filtering.")
        
        h, w = depth_map.shape
        # Convert depth to point cloud
        v, u = np.indices((h, w))
        z = depth_map.flatten()
        valid = z > 0
        
        if not np.any(valid):
            return depth_map
            
        z = z[valid]
        u = u.flatten()[valid]
        v = v.flatten()[valid]
        
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        pts = np.stack((x, y, z), axis=-1)
        
        # Apply filtering on the projected points
        filtered_pts, _ = _apply_statistical_filter(pts, None, k, alpha)
        
        # Convert back to depth map
        filtered_depth = np.zeros_like(depth_map)
        # We need to map the 3D points back to their original 2D pixel coordinates
        # Since we only removed points, we can use the Z value of the remaining points
        # to fill the new depth map at their re-projected locations.
        u_f = (filtered_pts[:, 0] * fx / filtered_pts[:, 2] + cx + 0.5).astype(int)
        v_f = (filtered_pts[:, 1] * fy / filtered_pts[:, 2] + cy + 0.5).astype(int)
        
        # Clip to ensure they are within bounds
        u_f = np.clip(u_f, 0, w - 1)
        v_f = np.clip(v_f, 0, h - 1)
        
        filtered_depth[v_f, u_f] = filtered_pts[:, 2]
        return filtered_depth

    # Case 2: Input is a point cloud
    if points is not None:
        return _apply_statistical_filter(points, colors, k, alpha)
    
    return None, None

def _apply_statistical_filter(points, colors, k, alpha):
    """Internal helper to apply the actual statistical logic to a point cloud."""
    if len(points) < k:
        return points, colors
        
    nbrs = NearestNeighbors(n_neighbors=k).fit(points)
    distances, _ = nbrs.kneighbors(points)

    mean_distances = np.mean(distances, axis=1)
    std_distances = np.std(distances, axis=1)
    threshold = mean_distances + alpha * std_distances

    valid_mask = mean_distances < threshold

    if colors is not None:
        return points[valid_mask], colors[valid_mask]
    return points[valid_mask], None


def DBSCAN_outliers_filter(points, eps=0.05, min_samples=20):
    # init a DBSCAN and apply it to point clouds
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(points)

    # detect all the outliers(label with -1)
    outlier_mask = labels == -1
    points = points[~outlier_mask]
    return points


def voxel_grid_downsampling(points, k=20, scale=1.0):
    """
    Estimate an appropriate voxel size based on the average distance between k-nearest neighbors.
    Parameters:
        points (ndarray): Nx3 array of 3D points.
        k (int): Number of nearest neighbors to consider.
        scale (float): Factor to scale the estimated distance.

    Returns:
        float: Estimated voxel size.
    """
    # first calculate the voxel size based on the k-nearest-neighbors distance and scale
    nbrs = NearestNeighbors(n_neighbors=k).fit(points)
    distances, _ = nbrs.kneighbors(points)
    avg_distance = np.mean(distances[:, 1:])  # Exclude self-distance (0)
    voxel_size = avg_distance * scale  # Scale factor

    # Convert numpy array to Open3D PointCloud object
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Apply voxel downsampling
    downsampled_pcd = pcd.voxel_down_sample(voxel_size)

    # Convert back to numpy array
    downsampled_points = np.asarray(downsampled_pcd.points)
    return downsampled_points


def gaussian_smoothing(points, sigma=0.6):
    """
    Apply Gaussian filtering to a 3D point cloud.

    Parameters:
        points (ndarray): Nx3 array of 3D points.
        sigma (float): Standard deviation for Gaussian kernel.

    Returns:
        ndarray: Smoothed 3D point cloud.
    """
    # Apply Gaussian filter to each axis separately
    smoothed_x = gaussian_filter(points[:, 0], sigma=sigma)
    smoothed_y = gaussian_filter(points[:, 1], sigma=sigma)
    smoothed_z = gaussian_filter(points[:, 2], sigma=sigma)

    smoothed_points = np.stack((smoothed_x, smoothed_y, smoothed_z), axis=-1)
    return smoothed_points


def bilateral_filter_2d(depth_image, d=5, sigma_color=0.005, sigma_space=5):
    """
    Apply bilateral filtering on a 2D depth image to preserve edges while smoothing noise.
    Input:
        depth_image - 2D numpy array (float32, in meters)
        d           - Diameter of each pixel neighborhood used during filtering
        sigma_color - Filter sigma in the color space (depth difference in meters)
        sigma_space - Filter sigma in the coordinate space (pixel distance)
    """
    # Ensure the depth image is float32 for OpenCV
    depth_f32 = depth_image.astype(np.float32)
    
    # Apply cv2.bilateralFilter
    # Note: sigma_color is small because depth is in meters (e.g., 0.005 = 5mm)
    filtered_depth = cv2.bilateralFilter(depth_f32, d, sigma_color, sigma_space)
    
    return filtered_depth
