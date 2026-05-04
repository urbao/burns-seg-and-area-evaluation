import csv
import numpy as np
import open3d as o3d
import trimesh
import os
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial.transform import Rotation
import sys
from pathlib import Path


# --- POWERPOINT FIXES AND HELPER FUNCTIONS ---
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
    elif (
        hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None
    ):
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
            baseColorFactor=[255, 255, 255, 255],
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
        if hasattr(geometry, "copy"):
            geometry = geometry.copy()
        apply_powerpoint_fixes(geometry)

    # trimesh handles extension-based export automatically
    geometry.export(output_path)
    print(f"Exported geometry to {output_path}")


def save_pointcloud_ply(outdir, pts3d, colors, mask, filename="scene.ply"):
    """Save multi-view point cloud as PLY."""
    pts = np.concatenate([p[m] for p, m in zip(pts3d, mask)])
    cols = np.concatenate([c[m] for c, m in zip(colors, mask)])

    pcd = trimesh.PointCloud(
        pts.reshape(-1, 3), colors=(cols.reshape(-1, 3) * 255).astype(np.uint8)
    )

    outfile = os.path.join(outdir, filename)
    pcd.export(outfile)
    print(f"Exported PLY to {outfile}")
    return outfile


def save_combined_depth_comparison(
    known_list, pred_list, output_dir, vmin=0.0, vmax=1.0
):
    """
    Save side-by-side comparison of known and predicted depths.
    """
    save_path = os.path.join(output_dir, "depth_comparisons")
    os.makedirs(save_path, exist_ok=True)

    for i, (k_depth, p_depth) in enumerate(zip(known_list, pred_list)):
        k_depth = k_depth.squeeze()
        p_depth = p_depth.squeeze()

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        def add_colorbar(im, ax):
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)
            plt.colorbar(im, cax=cax)

        im0 = axes[0].imshow(k_depth, cmap="jet", vmin=vmin, vmax=vmax)
        axes[0].set_title(f"View {i}: Known Depth")
        axes[0].axis("off")
        add_colorbar(im0, axes[0])

        im1 = axes[1].imshow(p_depth, cmap="jet", vmin=vmin, vmax=vmax)
        axes[1].set_title(f"View {i}: Pred Depth")
        axes[1].axis("off")
        add_colorbar(im1, axes[1])

        out_filename = os.path.join(save_path, f"comparison_view_{i:03d}.png")
        plt.tight_layout()
        plt.savefig(out_filename, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved depth comparisons to {save_path}")


def save_conf_map(rgb_imgs, depths, confs, output_dir):
    """
    Save visualization of RGB, Depth, and Confidence maps.
    """
    n_views = len(rgb_imgs)
    n_cols = min(n_views, 3)
    n_rows = (n_views + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols * 3, figsize=(4 * n_cols * 3, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_views):
        row, col = i // n_cols, (i % n_cols) * 3
        axes[row, col].imshow(rgb_imgs[i])
        axes[row, col].set_title(f"RGB {i}")
        axes[row, col].axis("off")

        axes[row, col + 1].imshow(depths[i], cmap="viridis")
        axes[row, col + 1].set_title(f"Depth {i}")
        axes[row, col + 1].axis("off")

        axes[row, col + 2].imshow(confs[i], cmap="jet")
        axes[row, col + 2].set_title(f"Conf {i}")
        axes[row, col + 2].axis("off")

    plt.tight_layout()
    viz_file = os.path.join(output_dir, "view_visualization.png")
    plt.savefig(viz_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved visualization to {viz_file}")


def export_reconstructed_scene(
    outdir, imgs, pts3d, mask, focals, cams2world, cam_size=0.05, as_pointcloud=True
):
    """
    Export the reconstructed 3D scene based on the official MASt3R/DUSt3R demo logic.
    Provides a GLB for the full scene (with images) and a PLY for the point cloud.
    """
    # Dynamic imports from dust3r.viz
    BASE_DIR = Path(__file__).parent.parent / "multi_frames" / "dust3r"
    if str(BASE_DIR) not in sys.path:
        sys.path.append(str(BASE_DIR))

    from dust3r.viz import (
        add_scene_cam,
        CAM_COLORS,
        OPENGL,
        pts3d_to_trimesh,
        cat_meshes,
    )
    from dust3r.utils.device import to_numpy

    pts3d = to_numpy(pts3d)
    imgs = to_numpy(imgs)
    focals = to_numpy(focals)
    cams2world = to_numpy(cams2world)
    mask = to_numpy(mask)

    # Apply gamma correction to images to compensate for darker appearance
    # in viewers without lighting (like MeshLab), matching Gradio's brightness
    imgs_corrected = []
    for img in imgs:
        if img.max() <= 1.01:
            img = np.clip(img, 0, 1)
            img = np.power(img, 1 / 0.7)  # Gamma > 1 brightens mid-tones
            img = (img * 255).astype(np.uint8)
        imgs_corrected.append(img)
    imgs = imgs_corrected

    scene = trimesh.Scene()

    # 1. Handle point cloud or mesh generation (Official MASt3R logic)
    if as_pointcloud:
        # Full pointcloud concatenation
        pts = np.concatenate([p[m] for p, m in zip(pts3d, mask)]).reshape(-1, 3)
        cols = np.concatenate([p[m] for p, m in zip(imgs, mask)]).reshape(-1, 3)

        valid_msk = np.isfinite(pts.sum(axis=1))

        if valid_msk.sum() == 0:
            print("Warning: No valid 3D points in scene, skipping point cloud export")
        else:
            pct = trimesh.PointCloud(pts[valid_msk], colors=cols[valid_msk])
            scene.add_geometry(pct)
    else:
        # Mesh generation
        meshes = []
        for i in range(len(imgs)):
            pts3d_i = pts3d[i].reshape(imgs[i].shape)
            msk_i = mask[i] & np.isfinite(pts3d_i.sum(axis=-1))
            meshes.append(pts3d_to_trimesh(imgs[i], pts3d_i, msk_i))
        mesh = trimesh.Trimesh(**cat_meshes(meshes))
        scene.add_geometry(mesh)

    # 2. Add each camera (Official MASt3R logic)
    # Extra brightness boost for camera frustum textures (MeshLab has no lighting)
    for i, pose_c2w in enumerate(cams2world):
        camera_edge_color = CAM_COLORS[i % len(CAM_COLORS)]
        # Boost brightness for camera textures to compensate for MeshLab's lack of lighting
        cam_img = imgs[i]
        # add_scene_cam handles the textured image quad internally
        add_scene_cam(
            scene,
            pose_c2w,
            camera_edge_color,
            cam_img,
            focals[i],
            imsize=imgs[i].shape[1::-1],
            screen_width=cam_size,
        )

    # 3. Apply the official orientation transform
    rot = np.eye(4)
    rot[:3, :3] = Rotation.from_euler("y", np.deg2rad(180)).as_matrix()
    scene.apply_transform(np.linalg.inv(cams2world[0] @ OPENGL @ rot))

    # 4. Export GLB (Official format)
    os.makedirs(outdir, exist_ok=True)
    glb_path = os.path.join(outdir, "reconstructed_scene.glb")
    scene.export(file_obj=glb_path)
    print(f"Exported scene to GLB: {glb_path}")

    return glb_path


def visualize(geometry, mode="mesh", window_name="3D Visualization"):
    """
    Visualize the geometry using Open3D.
    mode: 'mesh' or 'pointcloud'
    """
    if geometry is None:
        print("Warning: No geometry to visualize.")
        return

    if mode == "pointcloud":
        # If geometry is a trimesh.PointCloud
        if isinstance(geometry, trimesh.PointCloud):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(geometry.vertices)
            if hasattr(geometry, "colors") and geometry.colors is not None:
                colors = np.asarray(geometry.colors)
                if colors.dtype == np.uint8:
                    colors = colors.astype(np.float64) / 255.0
                pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
        # If geometry is a trimesh.Trimesh
        elif isinstance(geometry, trimesh.Trimesh):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(geometry.vertices)
            if (
                hasattr(geometry.visual, "vertex_colors")
                and geometry.visual.vertex_colors is not None
            ):
                colors = np.asarray(geometry.visual.vertex_colors)
                if colors.dtype == np.uint8:
                    colors = colors.astype(np.float64) / 255.0
                pcd.colors = o3d.utility.Vector3dVector(colors[:, :3])
        else:
            # Fallback for numpy arrays (if points passed directly)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(np.asarray(geometry))

        o3d.visualization.draw_geometries(
            [pcd], window_name=window_name, width=800, height=600
        )

    elif mode == "mesh":
        if not isinstance(geometry, trimesh.Trimesh):
            print("Error: Visualization mode 'mesh' requires a Trimesh object.")
            return

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(geometry.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(geometry.faces)

        if (
            hasattr(geometry.visual, "vertex_colors")
            and geometry.visual.vertex_colors is not None
        ):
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
