import time
import trimesh
from scipy.spatial import Delaunay

class DelaunayTriangulation:
    '''
    This class applies the Delaunay triangulation method (2D) to generate the mesh
    (triangles were generated based on the projection of 3D cloud points)
    '''
    def __init__(self, points):
        """
        Initialize with a set of 3D points.
        Args:
            points (ndarray): A Nx3 numpy array representing 3D points.
        """
        self.points = points
        self.triangulation = None
   
    def compute_triangulation(self):
        """
        Compute the Delaunay triangulation on the 2D projection of the points (x, y).
        If the Delaunay triangulation is used on the 3D point cloud directly, it will generate
        not a triangle, but a paramid-shape tetrahedron (4 faces). And this characteristic makes
        the Delaunay is not suitable for comverting 3D point clouds to mesh directly, we use it
        for the related-simple or almost-flat case only.
        """
        self.triangulation = Delaunay(self.points[:, :2])  # Use only x, y coordinates
        return self.triangulation
    
    def generate_mesh(self):
        """
        Generate a triangular mesh using the triangulation.
        """
        start_time = time.time()
        if self.triangulation is None:
            self.compute_triangulation()
        
        faces = self.triangulation.simplices  # Triangles defined by vertex indices
        mesh = trimesh.Trimesh(vertices=self.points, faces=faces, process=False)
        end_time = time.time()
        exec_time = end_time - start_time
        return mesh, exec_time
class DelaunayTriangulation:
    '''
    This class applies the Delaunay triangulation method (2D) to generate the mesh
    (triangles were generated based on the projection of 3D cloud points)
    '''
    def __init__(self, points):
        """
        Initialize with a set of 3D points.
        Args:
            points (ndarray): A Nx3 numpy array representing 3D points.
        """
        self.points = points
        self.triangulation = None
   
    def compute_triangulation(self):
        """
        Compute the Delaunay triangulation on the 2D projection of the points (x, y).
        If the Delaunay triangulation is used on the 3D point cloud directly, it will generate
        not a triangle, but a paramid-shape tetrahedron (4 faces). And this characteristic makes
        the Delaunay is not suitable for comverting 3D point clouds to mesh directly, we use it
        for the related-simple or almost-flat case only.
        """
        self.triangulation = Delaunay(self.points[:, :2])  # Use only x, y coordinates
        return self.triangulation
    
    def generate_mesh(self):
        """
        Generate a triangular mesh using the triangulation.
        """
        start_time = time.time()
        if self.triangulation is None:
            self.compute_triangulation()
        
        faces = self.triangulation.simplices  # Triangles defined by vertex indices
        mesh = trimesh.Trimesh(vertices=self.points, faces=faces, process=False)
        end_time = time.time()
        exec_time = end_time - start_time
        return mesh, exec_time