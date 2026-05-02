import time
import trimesh
import open3d as o3d
import numpy as np


class BallPivotingAlgorithm:
    """
    This class implements the Ball-Pivoting Algorithm to convert the point clouds to mesh
    (BPA reconstructs the surface by simulating different radii balls rolling around the point clouds)
    """

    def __init__(self, points, colors=None):
        """
        Initialize with a set of 3D points.
        Args:
            points (ndarray): A Nx3 numpy array representing 3D points.
            colors (ndarray): A Nx3 numpy array representing RGB colors (optional).
        """
        self.points = points
        self.colors = colors

    def generate_mesh(self):
        """
        Use the Ball Pivoting Algorithm to generate the mesh, and the radii is calculated based on the point clouds info

        Returns:
            trimesh.Trimesh: The generated mesh.
        """
        start_time = time.time()
        # Convert the point cloud into the Open3D PointCloud format
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points)

        # Estimate normals for the point cloud to aid in mesh reconstruction
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(k=30)

        # Automatically determine radii based on nearest neighbor distances
        distances = np.asarray(pcd.compute_nearest_neighbor_distance())
        avg_dist = np.mean(distances)
        radii = [
            avg_dist / 4,
            avg_dist / 3,
            avg_dist / 2,
            avg_dist,
            avg_dist * 1.5,
            avg_dist * 2.5,
            avg_dist * 3,
            avg_dist * 4,
        ]  # Adaptive ball radii

        # Apply the Ball Pivoting Algorithm using the provided radii
        # The different size of radii can let the ball adapting to different levels of surface detail
        # Smaller balls are better suited for high-detail areas, while larger balls work well for smooth, flat regions.
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd, o3d.utility.DoubleVector(radii)
        )

        # Convert the Open3D mesh to numpy arrays for further processing
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)

        # Use trimesh to build the final mesh
        mesh = trimesh.Trimesh(
            vertices=vertices, faces=triangles, vertex_colors=self.colors, process=False
        )
        end_time = time.time()
        exec_time = end_time - start_time
        return mesh, exec_time
