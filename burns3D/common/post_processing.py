import pymeshlab as ml
import numpy as np
import open3d as o3d
import time
from .convert import open3d_to_pymeshlab, pymeshlab_to_open3d

def postprocess_mesh(
    mesh, 
    smooth_iterations=10, 
    keep_largest_clusters_ratio=0.01, 
    fill_holes=True,
    decimation_fraction=None,
    remove_duplicates=True
):
    """
    Refine a 3D mesh using PyMeshLab.
    
    Args:
        mesh: open3d.geometry.TriangleMesh or pymeshlab.Mesh
        smooth_iterations: Number of Taubin smoothing passes.
        keep_largest_clusters_ratio: Fraction of faces below which small components are removed.
        fill_holes: Whether to close holes in the mesh.
        decimation_fraction: If set (0-1), reduces the face count to this fraction of the original.
        remove_duplicates: Whether to remove duplicate/unreferenced vertices and faces.
        
    Returns:
        cleaned_mesh: The processed open3d.geometry.TriangleMesh.
    """
    start_time = time.time()
    print(f"\n>> [Post-Processing] Starting mesh refinement...")

    # 1. Conversion to PyMeshLab MeshSet
    ms = ml.MeshSet()
    if isinstance(mesh, o3d.geometry.TriangleMesh):
        pm_mesh = open3d_to_pymeshlab(mesh)
    elif isinstance(mesh, ml.Mesh):
        pm_mesh = mesh
    else:
        # Fallback for trimesh if passed
        import trimesh
        if isinstance(mesh, trimesh.Trimesh):
            from .convert import trimesh_to_open3d
            pm_mesh = open3d_to_pymeshlab(trimesh_to_open3d(mesh))
        else:
            raise ValueError("Unsupported mesh type for post-processing.")

    ms.add_mesh(pm_mesh, "input_mesh")
    print(f"    Input: {ms.current_mesh().vertex_number()} vertices, {ms.current_mesh().face_number()} faces")

    # 2. Geometric Cleaning
    if remove_duplicates:
        ms.apply_filter('meshing_remove_duplicate_vertices')
        ms.apply_filter('meshing_remove_duplicate_faces')
        ms.apply_filter('meshing_remove_null_faces')
        ms.apply_filter('meshing_remove_unreferenced_vertices')

    # 3. Decimation (Optional)
    if decimation_fraction is not None and 0 < decimation_fraction < 1:
        target_faces = int(ms.current_mesh().face_number() * decimation_fraction)
        print(f"    Decimating to {target_faces} faces...")
        ms.apply_filter('meshing_decimation_quadric_edge_collapse', targetfacenum=target_faces)

    # 4. Hole Filling
    if fill_holes:
        print("    Closing holes...")
        # maxholesize: maximum number of boundary edges to close
        ms.apply_filter('meshing_close_holes', maxholesize=100)

    # 5. Taubin Smoothing
    if smooth_iterations > 0:
        print(f"    Applying Taubin smoothing ({smooth_iterations} iterations)...")
        # Taubin maintains volume better than Laplacian smoothing
        ms.apply_filter('apply_coord_taubin_smoothing', stepsmoothnum=smooth_iterations)

    # 6. Remove Small Connected Components
    print("    Removing isolated components...")
    total_faces = ms.current_mesh().face_number()
    min_faces = max(100, int(total_faces * keep_largest_clusters_ratio))
    ms.apply_filter('meshing_remove_connected_component_by_face_number', mincomponentsize=min_faces)

    # 7. Convert back to Open3D
    result_mesh = pymeshlab_to_open3d(ms.current_mesh())
    
    exec_time = time.time() - start_time
    print(f"    Refinement complete! Time: {exec_time:.2f}s")
    print(f"    Output: {len(result_mesh.vertices)} vertices, {len(result_mesh.triangles)} faces")
    
    return result_mesh
