import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

def centroid_distance_outliers_filter(points, percentile=95):
    '''
    removing outliers(percentile of distance from current point to center mass of point clouds) in a 3D point cloud 
    '''
    centroid = np.mean(points, axis=0)
    distances = np.linalg.norm(points - centroid, axis=1)
    return points[distances < np.percentile(distances, percentile)]

def statistical_outliers_filter(points, k=50, alpha=1.0):
    '''
    removing outliers(distance between the point to the k-nearest neighbors) in a 3D point cloud
    input:
        k     - k nearest neighbors used to calculate the mean/std distance
        alpha - ratio of standard deviation, if the point distance exceeds the mean + alpha * std, it will be viewed as outlier
    '''
    # apply K-nearest-neighbors, and calculate distance
    nbrs = NearestNeighbors(n_neighbors=k).fit(points)
    distances, _ = nbrs.kneighbors(points)

    # calculate mean/std of distances, and the threshold of outlier distance
    mean_distances = np.mean(distances, axis=1)
    std_distances = np.std(distances, axis=1)
    threshold = mean_distances + alpha * std_distances

    # filt the point clouds
    return points[mean_distances < threshold]

def DBSCAN_outliers_filter(points, eps=0.05, min_samples=20):
    # init a DBSCAN and apply it to point clouds
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(points)

    # detect all the outliers(label with -1)
    outlier_mask = (labels == -1)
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

def bilateral_smoothing(points, sigma_s=1.0, sigma_r=0.05):
    """
    Apply bilateral filtering to a 3D point cloud without using nearest neighbors.

    Parameters:
        points (ndarray): Nx3 array of 3D points.
        spatial_sigma (float): Standard deviation for spatial smoothing.
        range_sigma (float): Standard deviation for depth similarity smoothing.

    Returns:
        ndarray: Smoothed 3D point cloud.
    """
    # Calculate spatial Gaussian weights based on position
    smoothed_x = gaussian_filter(points[:, 0], sigma=sigma_s)
    smoothed_y = gaussian_filter(points[:, 1], sigma=sigma_s)
    smoothed_z = gaussian_filter(points[:, 2], sigma=sigma_s)

    # Compute difference from the original values
    diff_x = np.abs(points[:, 0] - smoothed_x)
    diff_y = np.abs(points[:, 1] - smoothed_y)
    diff_z = np.abs(points[:, 2] - smoothed_z)

    # Apply range Gaussian filtering (to reduce large variations)
    range_weight_x = np.exp(-diff_x**2 / (2 * sigma_r**2))
    range_weight_y = np.exp(-diff_y**2 / (2 * sigma_r**2))
    range_weight_z = np.exp(-diff_z**2 / (2 * sigma_r**2))

    # Combine both spatial and range filtering
    filtered_x = smoothed_x * range_weight_x + points[:, 0] * (1 - range_weight_x)
    filtered_y = smoothed_y * range_weight_y + points[:, 1] * (1 - range_weight_y)
    filtered_z = smoothed_z * range_weight_z + points[:, 2] * (1 - range_weight_z)

    return np.stack((filtered_x, filtered_y, filtered_z), axis=-1)