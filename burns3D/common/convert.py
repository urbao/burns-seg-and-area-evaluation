import open3d as o3d
import numpy as np
import trimesh
import pymeshlab

def trimesh_to_open3d(mesh):
    """
    Convert a Trimesh object to an Open3D TriangleMesh.
    """
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)

    # Check both mesh.vertex_colors and mesh.visual.vertex_colors
    colors = None
    if hasattr(mesh, "vertex_colors") and mesh.vertex_colors is not None:
        colors = np.asarray(mesh.vertex_colors)[:, :3]
    elif (
        hasattr(mesh, "visual")
        and hasattr(mesh.visual, "vertex_colors")
        and mesh.visual.vertex_colors is not None
    ):
        colors = np.asarray(mesh.visual.vertex_colors)[:, :3]

    if colors is not None:
        # Trimesh stores colors as uint8 [0,255], Open3D expects float64 [0.0,1.0]
        if colors.dtype == np.uint8:
            colors = colors.astype(np.float64) / 255.0
        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    
    o3d_mesh.compute_vertex_normals()
    return o3d_mesh


def open3d_to_trimesh(o3d_mesh):
    """
    Convert an Open3D TriangleMesh back to a Trimesh object.
    """
    # Extract vertices and faces as numpy arrays
    vertices = np.asarray(o3d_mesh.vertices)
    faces = np.asarray(o3d_mesh.triangles)

    # Initialize a dictionary to store initialization arguments
    kwargs = {"vertices": vertices, "faces": faces}

    # Handle vertex colors if they exist in the Open3D mesh
    if o3d_mesh.has_vertex_colors():
        # Open3D stores colors as float64 in range [0.0, 1.0]
        # Trimesh expects colors as uint8 in range [0, 255]
        vertex_colors = np.asarray(o3d_mesh.vertex_colors)
        kwargs["vertex_colors"] = (vertex_colors * 255).astype(np.uint8)

    # Handle vertex normals if they exist
    if o3d_mesh.has_vertex_normals():
        kwargs["vertex_normals"] = np.asarray(o3d_mesh.vertex_normals)

    # Create the Trimesh object
    # process=False prevents Trimesh from automatically merging vertices or altering the topology
    mesh = trimesh.Trimesh(**kwargs, process=False)

    return mesh


def open3d_to_pymeshlab(o3d_mesh):
    """
    Convert an Open3D TriangleMesh to a PyMeshLab Mesh.
    """
    vertices = np.asarray(o3d_mesh.vertices)
    faces = np.asarray(o3d_mesh.triangles)
    
    v_colors = None
    if o3d_mesh.has_vertex_colors():
        # Open3D [0, 1] RGB -> PyMeshLab [0, 1] RGBA
        v_colors = np.column_stack((np.asarray(o3d_mesh.vertex_colors), np.ones(len(vertices))))
    
    return pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces, v_color_matrix=v_colors)


def pymeshlab_to_open3d(pm_mesh):
    """
    Convert a PyMeshLab Mesh to an Open3D TriangleMesh.
    """
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(pm_mesh.vertex_matrix())
    o3d_mesh.triangles = o3d.utility.Vector3iVector(pm_mesh.face_matrix())
    
    if pm_mesh.has_vertex_color():
        # PyMeshLab [0, 1] RGBA -> Open3D [0, 1] RGB
        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(pm_mesh.vertex_color_matrix()[:, :3])
    
    o3d_mesh.compute_vertex_normals()
    return o3d_mesh
