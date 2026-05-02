import csv
import numpy as np
import open3d as o3d
import trimesh
import os

def apply_powerpoint_fixes(geometry):
    """
    Apply fixes to a trimesh or PointCloud object to ensure it displays correctly in PowerPoint.
    Includes gamma correction for colors and a dark shadow backface trick for meshes.
    """
    if geometry is None:
        return geometry

    # Handle lists recursively
    if isinstance(geometry, (list, tuple)):
        for item in geometry:
            apply_powerpoint_fixes(item)
        return geometry

    # Idempotency check
    if hasattr(geometry, "_powerpoint_fixed") and geometry._powerpoint_fixed:
        return geometry

    # Handle PointCloud
    if isinstance(geometry, trimesh.PointCloud):
        if hasattr(geometry, "colors") and geometry.colors is not None:
            colors = np.asarray(geometry.colors)
            # Scale float [0, 1] to uint8 [0, 255]
            if colors.dtype != np.uint8:
                colors = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
            # Apply inverse gamma correction (2.2)
            colors_linear = (colors.astype(np.float32) / 255.0) ** 2.2
            geometry.colors = (colors_linear * 255).astype(np.uint8)
        geometry._powerpoint_fixed = True
        return geometry

    # Handle Mesh
    mesh = geometry
    
    # 0. If mesh has textures, don't force ColorVisuals!
    if isinstance(mesh.visual, trimesh.visual.TextureVisuals):
        try:
            if hasattr(mesh.visual, "to_pbr"):
                mesh.visual = mesh.visual.to_pbr()
            if hasattr(mesh.visual, "material"):
                mesh.visual.material.metallicFactor = 0.0
                mesh.visual.material.roughnessFactor = 1.0
        except:
            pass
        geometry._powerpoint_fixed = True
        return mesh

    # 1. Ensure we have uint8 ColorVisuals for vertex-colored meshes
    colors = None
    if hasattr(mesh, "vertex_colors") and mesh.vertex_colors is not None:
        colors = np.asarray(mesh.vertex_colors)
    elif hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        colors = np.asarray(mesh.visual.vertex_colors)
    
    if colors is not None:
        # Scale float [0, 1] to uint8 [0, 255]
        if colors.dtype != np.uint8:
            colors = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=colors)

    # 2. Apply inverse gamma correction
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        colors = np.asarray(mesh.visual.vertex_colors)
        if colors.dtype == np.uint8:
            colors_linear = (colors.astype(np.float32) / 255.0) ** 2.2
            mesh.visual.vertex_colors = (colors_linear * 255).astype(np.uint8)

    # 3. Backface trick (only for meshes with faces)
    if (
        hasattr(mesh.visual, "vertex_colors")
        and mesh.visual.vertex_colors is not None
        and len(mesh.faces) > 0
    ):
        orig_vertices = mesh.vertices.copy()
        orig_faces = mesh.faces.copy()
        orig_colors = np.asarray(mesh.visual.vertex_colors).copy()

        back_vertices = orig_vertices.copy()
        back_colors = np.zeros_like(orig_colors)
        back_colors[:, :3] = 30  # Dark gray shadow
        if back_colors.shape[1] == 4:
            back_colors[:, 3] = 255

        num_orig_vertices = len(orig_vertices)
        back_faces = orig_faces[:, ::-1] + num_orig_vertices

        mesh.vertices = np.vstack((orig_vertices, back_vertices))
        mesh.faces = np.vstack((orig_faces, back_faces))
        mesh.visual.vertex_colors = np.vstack((orig_colors, back_colors))
    
    # 4. Force Unlit material with white base color for PowerPoint
    try:
        from trimesh.visual.material import PBRMaterial
        mesh.visual.material = PBRMaterial(
            unlit=True, 
            metallicFactor=0.0, 
            roughnessFactor=1.0,
            baseColorFactor=[255, 255, 255, 255]
        )
    except Exception:
        pass

    geometry._powerpoint_fixed = True
    return mesh

def export(geometry, output_path, fix_for_powerpoint=False):
    """
    Export the geometry (mesh or point cloud) to a file.
    Supports .obj, .ply, .glb.
    If fix_for_powerpoint is True, applies powerpoint-specific fixes before exporting.
    """
    if geometry is None:
        print("Warning: No geometry to export.")
        return

    if fix_for_powerpoint:
        # Create a copy if it's a mesh to avoid modifying the original in-memory object
        if hasattr(geometry, 'copy'):
            geometry = geometry.copy()
        apply_powerpoint_fixes(geometry)

    # trimesh handles extension-based export automatically
    geometry.export(output_path)
    print(f"Exported geometry to {output_path}")

def visualize(geometry, mode='mesh', window_name='3D Visualization'):
    """
    Visualize the geometry using Open3D.
    mode: 'mesh' or 'pointcloud'
    """
    if geometry is None:
        print("Warning: No geometry to visualize.")
        return

    if mode == 'pointcloud':
        # If geometry is a trimesh.PointCloud
        if isinstance(geometry, trimesh.PointCloud):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(geometry.vertices)
            if hasattr(geometry, 'colors') and geometry.colors is not None:
                colors = np.asarray(geometry.colors)
                if colors.dtype == np.uint8:
                    colors = colors.astype(np.float64) / 255.0
                pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
        # If geometry is a trimesh.Trimesh
        elif isinstance(geometry, trimesh.Trimesh):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(geometry.vertices)
            if hasattr(geometry.visual, 'vertex_colors') and geometry.visual.vertex_colors is not None:
                colors = np.asarray(geometry.visual.vertex_colors)
                if colors.dtype == np.uint8:
                    colors = colors.astype(np.float64) / 255.0
                pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
        else:
            # Fallback for numpy arrays (if points passed directly)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(np.asarray(geometry))
        
        o3d.visualization.draw_geometries([pcd], window_name=window_name, width=800, height=600)

    elif mode == 'mesh':
        if not isinstance(geometry, trimesh.Trimesh):
            print("Error: Visualization mode 'mesh' requires a Trimesh object.")
            return
            
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(geometry.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(geometry.faces)
        
        if hasattr(geometry.visual, 'vertex_colors') and geometry.visual.vertex_colors is not None:
            colors = np.asarray(geometry.visual.vertex_colors)
            if colors.dtype == np.uint8:
                colors = colors.astype(np.float64) / 255.0
            o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors[:, :3])
            
        o3d_mesh.compute_vertex_normals()
        o3d.visualization.draw_geometries(
            [o3d_mesh],
            window_name=window_name,
            width=800,
            height=600,
            mesh_show_wireframe=True,
            mesh_show_back_face=True,
        )

def compute_surface_area(mesh):
    """Compute and return the surface area in cm²."""
    if mesh is None:
        return 0.0
    return mesh.area * 10000  # Convert m² to cm²

def export_csv(filename, csv_data):
    """Export the data to the csv file"""
    with open(filename, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(csv_data)
    print(f"Results saved to {filename}")
