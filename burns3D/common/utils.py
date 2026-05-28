import csv
import numpy as np
import open3d as o3d
import trimesh
import os
import copy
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

def save_conf_map(rgb_imgs, pred_depths_raw, confs, known_depths, pred_depths, output_dir, rgb_paths=None):
    """
    Save visualization of RGB, RealSense Depth, Predicted Depth, and Confidence maps.
    Only shows titles on the first row and minimizes spacing between rows.
    Now includes a 6th column for the Difference (Error) Map.
    Also saves raw_predicted_depth, confidence, scaled_predicted_depth, and absolute relative error
    as separate images in each view's folder if rgb_paths is provided.
    """
    n_views = len(rgb_imgs)
    n_cols = 6  # Added a 6th column for Error Map
    
    fig, axes = plt.subplots(n_views, n_cols, figsize=(4.0 * n_cols, 2.0 * n_views), 
                             gridspec_kw={'hspace': 0.15, 'wspace': 0.1})
    
    if n_views == 1:
        axes = axes.reshape(1, -1)

    def add_colorbar(im, ax, label="", format='%.2f'):
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.05)
        vmin, vmax = im.get_clim()
        ticks = np.linspace(vmin, vmax, 5) 
        cbar = plt.colorbar(im, cax=cax, ticks=ticks, format=format)
        if label:
            cbar.set_label(label, fontsize=10)
        cbar.ax.tick_params(labelsize=10)

    rel_error_pcts = []
    for i in range(n_views):
        view_dir = None
        if rgb_paths is not None and len(rgb_paths) > i:
            view_dir = os.path.dirname(rgb_paths[i])

        # 1. RGB Image
        axes[i, 0].imshow(rgb_imgs[i])
        if i == 0: axes[i, 0].set_title("RGB") 
        axes[i, 0].axis("off")

        # 2. Predicted Depth Raw
        p_depth_raw = pred_depths_raw[i].squeeze()
        v_min = np.nanpercentile(p_depth_raw, 5)
        v_max = np.nanpercentile(p_depth_raw, 95)
        im1 = axes[i, 1].imshow(p_depth_raw, cmap="magma_r", vmin=v_min, vmax=v_max)
        if i == 0: axes[i, 1].set_title("Raw Predicted Depth (a.u.)", fontsize=12)
        add_colorbar(im1, axes[i, 1])
        axes[i, 1].axis("off")

        if view_dir is not None:
            plt.imsave(os.path.join(view_dir, "raw_predicted_depth.png"), p_depth_raw, cmap="magma_r", vmin=v_min, vmax=v_max)

        # 3. Confidence Score Map
        conf = confs[i].squeeze()
        im2 = axes[i, 2].imshow(conf, cmap="jet", vmin=0, vmax=1)
        if i == 0: axes[i, 2].set_title("Confidence", fontsize=12)
        add_colorbar(im2, axes[i, 2])
        axes[i, 2].axis("off")

        if view_dir is not None:
            plt.imsave(os.path.join(view_dir, "confidence.png"), conf, cmap="jet", vmin=0, vmax=1)

        # 4. RealSense Depth (Known)
        k_depth_for_diff = None
        if known_depths is not None and len(known_depths) > i:
            k_depth = known_depths[i].squeeze().copy()
            k_depth_for_diff = k_depth.copy()
            my_cmap = copy.copy(plt.get_cmap("magma_r"))
            my_cmap.set_bad(color='black')
            k_depth[k_depth <= 0] = np.nan
            im3 = axes[i, 3].imshow(k_depth, cmap=my_cmap, vmin=0.07, vmax=0.50)
            if i == 0: axes[i, 3].set_title("RealSense Depth (m)", fontsize=12)
            add_colorbar(im3, axes[i, 3])
        else:
            axes[i, 3].text(0.5, 0.5, "N/A", ha='center', va='center')
        axes[i, 3].axis("off")

        # 5. Predicted Depth
        p_depth = pred_depths[i].squeeze()
        im4 = axes[i, 4].imshow(p_depth, cmap="magma_r", vmin=0.07, vmax=0.50)
        if i == 0: axes[i, 4].set_title("Scaled Predicted Depth (m)", fontsize=12)
        add_colorbar(im4, axes[i, 4])
        axes[i, 4].axis("off")

        if view_dir is not None:
            plt.imsave(os.path.join(view_dir, "scaled_predicted_depth.png"), p_depth, cmap="magma_r", vmin=0.07, vmax=0.50)

        # 6. Relative Error Map (Percentage: abs(RS - Pred) / RS)
        if k_depth_for_diff is not None:
            k_depth_for_diff[k_depth_for_diff <= 0] = np.nan
            # Calculate Absolute Relative Error: |RS - Pred| / RS
            rel_error = np.abs(k_depth_for_diff - p_depth) / k_depth_for_diff
            rel_error_pct = rel_error * 100 # Convert to percentage
            
            valid_mask = ~np.isnan(rel_error_pct)
            
            # Treat NaN (no RealSense data) as 0% error for visualization
            rel_error_pct[~valid_mask] = 0.0
            rel_error_pcts.append(rel_error_pct)

            # Use 'hot' colormap: Black is 0%, Yellow/White is 8%+
            error_limit_pct = 8.0 
            my_rel_cmap = copy.copy(plt.get_cmap("hot"))
            
            im5 = axes[i, 5].imshow(rel_error_pct, cmap=my_rel_cmap, vmin=0, vmax=error_limit_pct)
            if i == 0: 
                axes[i, 5].set_title(f"Absolute Relative Error (%)", fontsize=12)
            add_colorbar(im5, axes[i, 5], format='%d')

            if view_dir is not None:
                plt.imsave(os.path.join(view_dir, "absolute_relative_error.png"), rel_error_pct, cmap=my_rel_cmap, vmin=0, vmax=error_limit_pct)
        else:
            axes[i, 5].text(0.5, 0.5, "N/A", ha='center', va='center')
        axes[i, 5].axis("off")

    plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.05)
    viz_file = os.path.join(output_dir, "viz_summary.png")
    plt.savefig(viz_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved visualization to {viz_file}")
    return rel_error_pcts


def export_reconstructed_scene(
    outdir, imgs, pts3d, mask, focals, cams2world, filename, cam_size=0.05, as_pointcloud=True
):
    """
    Export the reconstructed 3D scene based on the official MASt3R/DUSt3R demo logic.
    Provides a GLB for the full scene (with images) and a PLY for the point cloud.
    """
    # Dynamic imports from dust3r.viz
    BASE_DIR = Path(__file__).parent.parent / "models" / "dust3r"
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
    glb_path = os.path.join(outdir, filename)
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
