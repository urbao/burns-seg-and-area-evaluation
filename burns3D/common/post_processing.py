import pymeshlab as ml
import numpy as np
import open3d as o3d
import trimesh
import time
from .convert import open3d_to_pymeshlab, pymeshlab_to_open3d, open3d_to_trimesh

def tsdf_fusion_mesh(
    depths,
    colors,
    intrinsics,
    cam_poses,
    masks=None,
    voxel_length=0.001,
    sdf_trunc=0.02,
    depth_trunc=3.0,
    debug=True,
):
    """
    Fuse RGB-D frames into a mesh using TSDF volume integration.
    """
    if debug:
        print(f"\n>> [TSDF Fusion] Starting integration...")
        print(f"    Voxel size: {voxel_length}m, SDF trunc: {sdf_trunc}m, Depth trunc: {depth_trunc}m")

    height, width = depths[0].shape
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
        width, height,
        intrinsics[0, 0], intrinsics[1, 1],
        intrinsics[0, 2], intrinsics[1, 2],
    )

    for i, (depth, color, pose) in enumerate(zip(depths, colors, cam_poses)):
        # Ensure depth is in mm for Open3D (scale 10000.0 as per main_deprecated.py)
        depth_img = np.ascontiguousarray((depth * 10000).astype(np.uint16))
        color_img = np.ascontiguousarray((color * 255).astype(np.uint8))
        
        if masks is not None:
            mask = masks[i].astype(bool) # Ensure boolean
            depth_img[~mask] = 0
            # Apply mask to color
            mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
            color_img[~mask_3d] = 0

        color_o3d = o3d.geometry.Image(color_img)
        depth_o3d = o3d.geometry.Image(depth_img)

        extrinsic = np.linalg.inv(pose)

        try:
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d,
                depth_o3d,
                depth_scale=10000.0,
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intrinsic_o3d, extrinsic)
        except Exception as e:
            print(f"    Warning: Failed to integrate frame {i}: {e}")

    mesh = volume.extract_triangle_mesh()
    pcd = volume.extract_point_cloud()
    mesh.compute_vertex_normals()

    if debug:
        print(f"    Mesh extracted: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    return mesh, pcd


def reconstruct_bpa_mesh(pcd, voxel_length, debug=True):
    """
    Reconstruct a mesh from a point cloud using the Ball-Pivoting Algorithm (BPA).
    """
    if debug:
        print(f"\n>> [BPA Reconstruction] Starting...")

    # Estimate normals if not present
    if not pcd.has_normals():
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_length * 5, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(100)

    # BPA radii
    radii = [voxel_length * 0.8, voxel_length * 1.0, voxel_length * 1.2, voxel_length * 1.5]
    
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii)
    )
    
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    if debug:
        print(f"    BPA Mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    return mesh

def apply_powerpoint_fixes(geometry, apply_gamma_correction):
    """
    Apply fixes to ensure 3D models display correctly in PowerPoint (gamma correction, backface trick).
    """
    if geometry is None:
        return geometry

    # Recursive call for list or tuple
    if isinstance(geometry, (list, tuple)):
        for item in geometry:
            apply_powerpoint_fixes(item, apply_gamma_correction)
        return geometry

    # PointCloud fix
    if isinstance(geometry, trimesh.PointCloud):
        if hasattr(geometry, "colors") and geometry.colors is not None:
            colors = np.asarray(geometry.colors)
            # Ensure uint8 format
            if colors.dtype != np.uint8:
                colors = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
            
            # Apply Gamma Correction based on parameter
            if apply_gamma_correction:
                colors_linear = (colors.astype(np.float32) / 255.0) ** 2.2
                geometry.colors = (colors_linear * 255).astype(np.uint8)
            else:
                geometry.colors = colors
        return geometry

    # Mesh fix
    mesh = geometry
    # Skip if it has texture visuals
    if isinstance(mesh.visual, trimesh.visual.TextureVisuals):
        return mesh

    # Get original colors
    colors = None
    if hasattr(mesh, "vertex_colors") and mesh.vertex_colors is not None:
        colors = np.asarray(mesh.vertex_colors)
    elif hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        colors = np.asarray(mesh.visual.vertex_colors)
    
    if colors is not None:
        # Ensure uint8 format
        if colors.dtype != np.uint8:
            colors = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
        
        # Determine final colors based on gamma parameter
        if apply_gamma_correction:
            colors_linear = (colors.astype(np.float32) / 255.0) ** 2.2
            final_colors = (colors_linear * 255).astype(np.uint8)
        else:
            final_colors = colors

        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=final_colors)

    # Backface trick (adding internal faces to handle transparency/lighting issues in PowerPoint)
    if len(mesh.faces) > 0:
        orig_vertices = mesh.vertices.copy()
        orig_faces = mesh.faces.copy()
        orig_colors = np.asarray(mesh.visual.vertex_colors).copy()

        back_vertices = orig_vertices.copy()
        back_colors = np.zeros_like(orig_colors)
        back_colors[:, :3] = 30  # Dark gray shadow for the backfaces
        if back_colors.shape[1] == 4: 
            back_colors[:, 3] = 255

        # Invert face winding for backfaces
        back_faces = orig_faces[:, ::-1] + len(orig_vertices)

        mesh.vertices = np.vstack((orig_vertices, back_vertices))
        mesh.faces = np.vstack((orig_faces, back_faces))
        mesh.visual.vertex_colors = np.vstack((orig_colors, back_colors))
    
    # Force Unlit material with white base color for PowerPoint compatibility
    try:
        from trimesh.visual.material import PBRMaterial
        # PowerPoint favors low metallic and high roughness for vertex colors
        mesh.visual.material = PBRMaterial(
            unlit=True, 
            metallicFactor=0.0, 
            roughnessFactor=1.0,
            baseColorFactor=[255, 255, 255, 255]
        )
    except Exception:
        pass

    return mesh

def export_mesh_obj_fixed(mesh, output_path, apply_gamma_correction=False):
    """
    Export mesh to OBJ without gamma correction
    """
    if isinstance(mesh, o3d.geometry.TriangleMesh):
        mesh = open3d_to_trimesh(mesh)

    mesh.export(output_path)
    print(f"    Exported OBJ to {output_path}")

def export_mesh_glb_fixed(mesh, output_path, apply_gamma_correction=True):
    """
    Export mesh to GLB with PowerPoint fixes.
    """
    if isinstance(mesh, o3d.geometry.TriangleMesh):
        mesh = open3d_to_trimesh(mesh)
    
    mesh = apply_powerpoint_fixes(mesh, apply_gamma_correction)
    mesh.export(output_path)
    print(f"    Exported GLB to {output_path}")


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
        smooth_iterations: Number of Laplacian smoothing passes.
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
        # ms.apply_filter('apply_coord_taubin_smoothing', stepsmoothnum=smooth_iterations)
        # But Laplacian filter can fix the jagged edges of TSDF volume
        ms.apply_filter('apply_coord_laplacian_smoothing', stepsmoothnum=smooth_iterations, boundary=True, cotangentweight=True, selected=False)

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
