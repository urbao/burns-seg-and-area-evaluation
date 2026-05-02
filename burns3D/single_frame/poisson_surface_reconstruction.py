import time
import trimesh
import open3d as o3d
import numpy as np
from sklearn.neighbors import NearestNeighbors

def transfer_colors(mesh_vertices, point_cloud_points, point_cloud_colors):
    """Transfer colors from point cloud to mesh vertices using nearest neighbor."""
    if point_cloud_colors is None:
        return None

    nbrs = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(point_cloud_points)
    _, indices = nbrs.kneighbors(mesh_vertices)
    return point_cloud_colors[indices.flatten()]

class PoissonSurfaceReconstruction:
    """
    This class implements the Poisson Surface Reconstruction method to generate the mesh from the 3D point clouds
    (PSR used the normal vector of point cloud to form Poisson equations, and solve the mesh by solving the equation)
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

    def generate_mesh(self, depth=9):
        """
        Use the Poisson Surface Reconstruction to generate the mesh
        depth: tree depth, affect the mesh precision and calculation required resource
        """
        start_time = time.time()
        # convert the point cloud into the open3D cloud points format
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points)
        # using KDTree to search the neighbor points, and use neighbor points to estimate the normal vector of every cloud points,
        # radius: search radius for the KDTree
        # max_nn: max considered neighbors points for each cloud points
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )

        # make sure the normal vectors has same direction, reducing the dis-continuity when reconstructing
        # k (int) – Number of k nearest neighbors used in constructing the Riemannian graph used to propagate normal orientation.
        pcd.orient_normals_consistent_tangent_plane(k=30)
        # Poisson Surface Reconstruction, and return the mesh and densities of each vertices(used for later filtering)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth
        )

        # convert the vertices and triangles to numpy array for further calculation
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        # only preserve the most 95% dense vertices, and remap the vertices index using index_map
        density_threshold = np.quantile(densities, 0.05)
        valid_vertices = densities >= density_threshold
        valid_indices = np.nonzero(valid_vertices)[0]
        index_map = {old: new for new, old in enumerate(valid_indices)}
        # valid_triangles: only triangles with all the vertices within valid_vertices set is viewed as valid triangles
        valid_triangles = np.all(np.isin(triangles, valid_indices), axis=1)
        new_triangles = np.vectorize(index_map.get)(triangles[valid_triangles])
        # use trimesh to build the final mesh
        vertex_colors = None
        if self.colors is not None:
            vertex_colors = transfer_colors(
                vertices[valid_vertices], self.points, self.colors
            )
        mesh = trimesh.Trimesh(
            vertices=vertices[valid_vertices],
            faces=new_triangles,
            vertex_colors=vertex_colors,
            process=False,
        )
        end_time = time.time()
        exec_time = end_time - start_time
        return mesh, exec_time
