#!/usr/bin/env python3
"""
Pow3R 3D Reconstruction with Known Depth and Intrinsics

This script reconstructs a 3D model from RGB-D images with known camera intrinsics
using the Pow3R model (CVPR 2025).

Usage:
    python reconstruct_with_depth.py --data_dir ./data/box/ --fx 1108 --fy 1108 --cx 640 --cy 360
"""

import os
import sys
import cv2
import argparse
import numpy as np
import torch
import trimesh
import pymeshlab
import open3d as o3d
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
from tqdm import tqdm
from mpl_toolkits.axes_grid1 import make_axes_locatable

sys.path.insert(0, str(Path(__file__).parent))
from common import utils, loader, pre_processing, post_processing

import pow3r.tools.path_to_dust3r
from dust3r.utils.device import to_numpy, todevice
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from pow3r.model import inference as supr
from dust3r.viz import pts3d_to_trimesh, cat_meshes, add_scene_cam, CAM_COLORS, OPENGL


def open3d_to_trimesh(o3d_mesh):
    """Convert an Open3D TriangleMesh to a Trimesh object."""
    vertices = np.asarray(o3d_mesh.vertices)
    faces = np.asarray(o3d_mesh.triangles)
    kwargs = {"vertices": vertices, "faces": faces}
    if o3d_mesh.has_vertex_colors():
        vertex_colors = np.asarray(o3d_mesh.vertex_colors)
        print(
            f"   DEBUG: O3D colors shape: {vertex_colors.shape}, dtype: {vertex_colors.dtype}"
        )
        kwargs["vertex_colors"] = (vertex_colors * 255).astype(np.uint8)
    if o3d_mesh.has_vertex_normals():
        kwargs["vertex_normals"] = np.asarray(o3d_mesh.vertex_normals)
    mesh = trimesh.Trimesh(**kwargs, process=False)
    print(f"   DEBUG: Trimesh has visual: {hasattr(mesh, 'visual')}")
    if hasattr(mesh, "visual") and hasattr(mesh.visual, "vertex_colors"):
        print(
            f"   DEBUG: Trimesh visual.vertex_colors: {mesh.visual.vertex_colors.shape}"
        )
    return mesh


RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST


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




def parse_args():
    parser = argparse.ArgumentParser(
        description="Pow3R 3D Reconstruction with Known Depth"
    )
    parser.add_argument(
        "--data_dir", type=str, default="./data/box/", help="Path to data directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output/",
        help="Output directory for reconstructed models",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="checkpoints/Pow3R_ViTLarge_BaseDecoder_512_linear.pth",
        help="Path to Pow3R checkpoint",
    )

    parser.add_argument("--fx", type=float, default=654.817, help="Focal length x")
    parser.add_argument("--fy", type=float, default=654.817, help="Focal length y")
    parser.add_argument(
        "--cx", type=float, default=642.300537, help="Principal point x"
    )
    parser.add_argument(
        "--cy", type=float, default=363.090118, help="Principal point y"
    )

    parser.add_argument(
        "--depth_scale",
        type=float,
        default=0.0001,
        help="Scale factor to convert depth to meters",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--min_conf_thr", type=float, default=0.5)
    parser.add_argument("--niter", type=int, default=300)
    parser.add_argument(
        "--schedule", type=str, default="cosine", choices=["linear", "cosine"]
    )
    parser.add_argument("--as_pointcloud", action="store_true")
    parser.add_argument("--cam_size", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--metric_scale",
        action="store_true",
        help="Recover metric scale using known depth",
    )

    parser.add_argument(
        "--mask_pow3r_input",
        action="store_true",
        help="Apply mask to Pow3R input (RGB and depth)",
    )
    parser.add_argument(
        "--mask_background",
        action="store_true",
        default=False,
        help="Use mask for TSDF fusion to generate object-only 3D model",
    )

    parser.add_argument(
        "--tsdf", action="store_true", help="Export mesh using TSDF fusion"
    )
    parser.add_argument(
        "--tsdf_voxel",
        type=float,
        default=0.004,
        help="TSDF voxel size in meters (default: 0.004)",
    )
    # parser.add_argument('--tsdf_trunc', type=float, default=0.02,
    #                     help='TSDF truncation distance in meters (default: 0.02)')
    parser.add_argument(
        "--tsdf_depth_max",
        type=float,
        default=3.0,
        help="Maximum depth for TSDF integration in meters (default: 3.0)",
    )

    parser.add_argument(
        "--smooth_mesh",
        action="store_true",
        help="Apply post-processing to TSDF mesh (smooth, clean, remove small clusters)",
    )
    parser.add_argument(
        "--smooth_iterations",
        type=int,
        default=10,
        help="Taubin smoothing iterations (default: 10)",
    )
    parser.add_argument(
        "--keep_clusters_ratio",
        type=float,
        default=0.01,
        help="Keep clusters with at least this ratio of total triangles (default: 0.01)",
    )
    parser.add_argument(
        "--bilateral_filter",
        action="store_true",
        help="Apply bilateral filter to depth maps before reconstruction",
    )
    parser.add_argument(
        "--bilateral_d",
        type=int,
        default=5,
        help="Diameter of pixel neighborhood for bilateral filter (default: 5)",
    )
    parser.add_argument(
        "--bilateral_sigma_color",
        type=float,
        default=25,
        help="Filter sigma in color space (default: 25)",
    )
    parser.add_argument(
        "--bilateral_sigma_space",
        type=float,
        default=25,
        help="Filter sigma in spatial coordinate (default: 25)",
    )
    parser.add_argument(
        "--statistical_filter",
        action="store_true",
        help="Apply statistical outlier removal to depth maps",
    )
    parser.add_argument(
        "--statistical_nb_neighbors",
        type=int,
        default=20,
        help="Number of neighbors for statistical outlier removal (default: 20)",
    )
    parser.add_argument(
        "--statistical_std_ratio",
        type=float,
        default=2.0,
        help="Standard deviation ratio for statistical outlier removal (default: 2.0)",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    images_dir = Path(args.data_dir) / "images"
    image_files = sorted(
        list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    )
    if not image_files:
        raise ValueError(f"No images found in {images_dir}")
    print(f"Found {len(image_files)} images")

    # 1. Load Images
    print("\nLoading images...")
    imgs = load_images(
        [str(p) for p in image_files],
        size=args.resolution,
        square_ok=False,
        verbose=True,
    )
    target_h, target_w = imgs[0]["img"].shape[-2:]

    with Image.open(image_files[0]) as first_img:
        original_w, original_h = first_img.size

    # 2. Setup Intrinsics
    K_scaled = setup_intrinsics(args, original_w, original_h, target_w, target_h)

    # 3. Load & Preprocess Depths and Masks
    print("\nLoading depth and masks...")
    known_depths, valid_masks = load_and_preprocess_dataset(
        args, image_files, imgs, target_w, target_h
    )

    # Set intrinsics into image dict
    for i in range(len(imgs)):
        imgs[i]["camera_intrinsics"] = torch.from_numpy(K_scaled).float()

    # 4. Load Model & Run Inference
    print(f"\nLoading model from {args.ckpt_path}...")
    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    slider = supr.AsymmetricSliding(
        crop_resolution=(384, 512),
        bootstrap_depth="c2f_both",
        fix_rays="full",
        sparsify_depth=1.1,
    )
    slider.load_from_checkpoint(ckpt)
    slider = slider.to(args.device)

    scene_graph = "complete" if len(imgs) <= 10 else "swin-3"
    pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True)

    results = run_pow3r_pairwise_inference(slider, pairs, args.device)
    view1, view2, pred1, pred2 = collate_inference_results(results, args.device)

    # 5. Global Alignment
    print("\nRunning global alignment...")
    output = {"view1": view1, "view2": view2, "pred1": pred1, "pred2": pred2}
    mode = (
        GlobalAlignerMode.ModularPointCloudOptimizer
        if len(imgs) > 2
        else GlobalAlignerMode.PairViewer
    )
    scene = global_aligner(output, device=args.device, mode=mode, verbose=True)

    if mode == GlobalAlignerMode.ModularPointCloudOptimizer:
        known_K = [torch.from_numpy(K_scaled).float() for _ in range(len(imgs))]
        scene.preset_intrinsics(known_K)
        loss = scene.compute_global_alignment(
            init="mst", niter=args.niter, schedule=args.schedule, lr=0.01
        )
        print(f"Global alignment loss: {loss:.6f}")

    # 6. Extract 3D Data & Metric Scale
    print("\nExtracting 3D reconstruction...")
    rgbimg = scene.imgs
    focals = scene.get_focals().cpu()
    cams2world = scene.get_im_poses().cpu()
    pts3d = to_numpy(scene.get_pts3d())
    msk = to_numpy(scene.get_masks())

    if args.mask_background:
        msk = [m & vm for m, vm in zip(msk, valid_masks)]

    pred_depths_scale = None
    metric_scale_factor = 1.0
    pred_depths = to_numpy(scene.get_depthmaps())
    if args.metric_scale:
        # calculate the metric recovery scale by the confidence score
        confs = to_numpy([c for c in scene.im_conf])
        metric_scale_factor = compute_metric_scale_factor(
            pred_depths, known_depths, msk, confs, args.min_conf_thr
        )

    pts3d = [p * metric_scale_factor for p in pts3d]
    pred_depths_scale = [p * metric_scale_factor for p in pred_depths]
    cams2world = cams2world.clone()
    cams2world[:, :3, 3] *= metric_scale_factor

    # 7. Mesh Pipeline (TSDF/BPA)
    tsdf_areas = None
    bpa_areas = None
    if args.tsdf:
        # tsdf_depths = pred_depths_scale if args.metric_scale else to_numpy(scene.get_depthmaps())
        tsdf_depths = pred_depths_scale
        tsdf_masks = valid_masks if args.mask_background else None
        tsdf_mesh, tsdf_areas, bpa_areas = generate_mesh_pipeline(
            args, tsdf_depths, rgbimg, K_scaled, to_numpy(cams2world), tsdf_masks
        )

    # 8. Export & Visualization
    print("\nExporting results...")
    glb_file = convert_scene_to_glb(
        args.output_dir,
        rgbimg,
        pts3d,
        msk,
        focals,
        cams2world,
        args.cam_size,
        args.as_pointcloud,
    )
    ply_file = save_pointcloud_ply(args.output_dir, pts3d, rgbimg, msk)
    save_combined_depth_comparison(
        known_depths, pred_depths_scale, args.output_dir, vmin=0, vmax=1.0
    )

    depths = to_numpy(scene.get_depthmaps())
    confs = to_numpy([c for c in scene.im_conf])
    save_conf_map(imgs, rgbimg, depths, confs, args.output_dir)

    print("\n" + "=" * 60)
    print("Reconstruction completed!")
    print(f"GLB: {glb_file}")
    print(f"PLY: {ply_file}")
    if args.tsdf and tsdf_areas and bpa_areas:
        print("-" * 60)
        print("Mesh Surface Area Report (cm^2):")
        print(
            f"  [TSDF Volume] Raw: {tsdf_areas[0]:.2f}  ->  Final: {tsdf_areas[1]:.2f}"
        )
        print(f"  [BPA Method]  Raw: {bpa_areas[0]:.2f}  ->  Final: {bpa_areas[1]:.2f}")

        tsdf_diff = (tsdf_areas[1] - tsdf_areas[0]) / tsdf_areas[0] * 100
        bpa_diff = (bpa_areas[1] - bpa_areas[0]) / bpa_areas[0] * 100
        print(f"  * TSDF Volume changed by {tsdf_diff:+.1f}%")
        print(f"  * BPA Method changed by {bpa_diff:+.1f}%")
    print("=" * 60)


def setup_intrinsics(args, original_w, original_h, target_w, target_h):
    """Initialize and scale camera intrinsics matrix."""
    if args.fx is None:
        print("Using default intrinsics for 1280x720 (FOV ~60 deg)")
        fx = fy = 1280 / (2 * np.tan(np.deg2rad(30)))
        cx, cy = 640, 360
    else:
        fx, fy, cx, cy = args.fx, args.fy, args.cx, args.cy

    K = create_intrinsics_matrix(fx, fy, cx, cy)
    print(f"Camera Intrinsics:\n{K}")

    scale_x = target_w / original_w
    scale_y = target_h / original_h

    K_scaled = K.copy()
    K_scaled[0, 0] *= scale_x
    K_scaled[1, 1] *= scale_y
    K_scaled[0, 2] *= scale_x
    K_scaled[1, 2] *= scale_y
    print(f"Scaled Intrinsics for {target_w}x{target_h}:\n{K_scaled}")

    return K_scaled


def load_and_preprocess_dataset(args, image_files, imgs, target_w, target_h):
    """Load depth maps and masks, apply filters, and prepare model inputs."""
    depth_dir = Path(args.data_dir) / "depth"
    mask_dir = Path(args.data_dir) / "masks"

    known_depths = []
    valid_masks = []

    for i, img_path in enumerate(image_files):
        stem = img_path.stem
        depth_path = depth_dir / f"{stem}.raw"
        mask_path = mask_dir / f"{stem}.png"

        if depth_path.exists():
            depth = load_depth_image(depth_path, args.depth_scale)
            depth_resized = cv2.resize(
                depth, (target_w, target_h), interpolation=cv2.INTER_NEAREST
            )

            if args.bilateral_filter:
                valid_depth_mask = depth_resized > 0
                depth_mm = (depth_resized / args.depth_scale).astype(np.float32)
                depth_filtered_mm = cv2.bilateralFilter(
                    depth_mm,
                    args.bilateral_d,
                    args.bilateral_sigma_color,
                    args.bilateral_sigma_space,
                )
                depth_resized = depth_filtered_mm * args.depth_scale
                depth_resized[~valid_depth_mask] = 0.0

            if args.statistical_filter:
                depth_resized = apply_statistical_outlier_removal(
                    depth_resized,
                    args.statistical_nb_neighbors,
                    args.statistical_std_ratio,
                    args.fx,
                    args.fy,
                    args.cx,
                    args.cy,
                )
        else:
            print(f"Warning: No depth for {stem}")
            depth_resized = np.zeros((target_h, target_w))

        if mask_path.exists():
            mask = load_mask_image(mask_path)
            mask_resized = np.array(
                Image.fromarray(mask).resize((target_w, target_h), RESAMPLE_NEAREST)
            )
        else:
            mask_resized = np.ones((target_h, target_w), dtype=bool)

        valid_mask = (depth_resized > 0) & mask_resized

        if args.mask_pow3r_input:
            depth_masked = depth_resized.copy()
            depth_masked[~mask_resized] = 0
            imgs[i]["depthmap"] = torch.from_numpy(depth_masked).float()

            mask_tensor = (
                torch.from_numpy(mask_resized)
                .to(imgs[i]["img"].device)
                .unsqueeze(0)
                .unsqueeze(0)
                .float()
            )
            imgs[i]["img"] = imgs[i]["img"] * mask_tensor + (-1) * (1 - mask_tensor)

            print(
                f"  {stem}: depth range [{depth_masked.min():.3f}, {depth_masked.max():.3f}], "
                f"masked {100 * (1 - mask_resized.mean()):.1f}% background"
            )
        else:
            imgs[i]["depthmap"] = torch.from_numpy(depth_resized).float()
            print(
                f"  {stem}: depth range [{depth_resized.min():.3f}, {depth_resized.max():.3f}]"
            )

        imgs[i]["valid_mask"] = torch.from_numpy(depth_resized > 0)
        known_depths.append(depth_resized)
        valid_masks.append(valid_mask)

    return known_depths, valid_masks


def export_mesh_glb_fixed(mesh, output_path):
    """Export the mesh to a GLB file with proper vertex color handling for PowerPoint."""
    if mesh is None:
        return
    apply_powerpoint_fixes(mesh)
    mesh.export(output_path)
    print(f"Exported GLB to {output_path}")


def generate_mesh_pipeline(args, tsdf_depths, rgbimg, K_scaled, tsdf_poses, tsdf_masks):
    """Execute TSDF Fusion, Ball-Pivoting Algorithm, and PyMeshLab post-processing for both approaches."""
    # 1. TSDF Fusion
    tsdf_mesh, tsdf_pcd, tsdf_voxel_pcd = tsdf_fusion_mesh(
        depths=tsdf_depths,
        colors=to_numpy(rgbimg),
        intrinsics=K_scaled,
        cam_poses=tsdf_poses,
        masks=tsdf_masks,
        voxel_length=args.tsdf_voxel,
        sdf_trunc=args.tsdf_voxel * 4,
        depth_trunc=args.tsdf_depth_max,
    )

    # Save Raw TSDF Volume Mesh (OBJ + GLB)
    raw_tsdf_trimesh = open3d_to_trimesh(tsdf_mesh)
    utils.export_mesh(
        mesh=raw_tsdf_trimesh,
        output_path=os.path.join(args.output_dir, "02_tsdf_volume_raw.obj"),
    )
    export_mesh_glb_fixed(
        mesh=raw_tsdf_trimesh,
        output_path=os.path.join(args.output_dir, "02_tsdf_volume_raw.glb"),
    )

    print("Filtering for the TSDF point cloud...")
    cl, ind = tsdf_pcd.remove_statistical_outlier(nb_neighbors=150, std_ratio=1.5)
    filtered_pcd = tsdf_pcd.select_by_index(ind)

    filtered_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.tsdf_voxel * 50, max_nn=30
        )
    )
    filtered_pcd.orient_normals_consistent_tangent_plane(100)

    # 3. Ball-Pivoting Algorithm (BPA)
    print("Reconstructing mesh using Ball-Pivoting...")
    radii = [args.tsdf_voxel * 1.0, args.tsdf_voxel * 1.2, args.tsdf_voxel * 1.5]

    bpa_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        filtered_pcd, o3d.utility.DoubleVector(radii)
    )

    bpa_mesh.vertex_colors = filtered_pcd.colors
    bpa_mesh.remove_degenerate_triangles()
    bpa_mesh.remove_duplicated_triangles()
    bpa_mesh.remove_duplicated_vertices()
    bpa_mesh.remove_non_manifold_edges()
    bpa_mesh.compute_vertex_normals()

    # Save Raw BPA Mesh (OBJ + GLB)
    raw_bpa_trimesh = open3d_to_trimesh(bpa_mesh)
    utils.export_mesh(
        mesh=raw_bpa_trimesh,
        output_path=os.path.join(args.output_dir, "03_tsdf_bpa_raw.obj"),
    )
    export_mesh_glb_fixed(
        mesh=raw_bpa_trimesh,
        output_path=os.path.join(args.output_dir, "03_tsdf_bpa_raw.glb"),
    )

    # 4. PyMeshLab Post-Processing (Reusable Function)
    def apply_meshlab_pipeline_to_trimesh(o3d_mesh, base_name):
        """Apply PyMeshLab post-processing and save as OBJ + GLB."""
        ms = pymeshlab.MeshSet()

        # Use ml.Mesh constructor directly to preserve vertex colors
        vertices = np.asarray(o3d_mesh.vertices)
        faces = np.asarray(o3d_mesh.triangles)
        v_colors = None
        if o3d_mesh.has_vertex_colors():
            v_colors = np.column_stack(
                (np.asarray(o3d_mesh.vertex_colors), np.ones(len(vertices)))
            )

        m = pymeshlab.Mesh(
            vertex_matrix=vertices, face_matrix=faces, v_color_matrix=v_colors
        )
        ms.add_mesh(m, "original_mesh")

        raw_area = ms.get_geometric_measures()["surface_area"] * 10000.0
        ms.meshing_decimation_clustering(threshold=pymeshlab.PercentageValue(0.04))
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_duplicate_vertices()
        ms.meshing_remove_null_faces()
        ms.meshing_remove_unreferenced_vertices()
        ms.meshing_remove_connected_component_by_face_number(mincomponentsize=50)
        ms.apply_coord_laplacian_smoothing(stepsmoothnum=1, cotangentweight=False)
        ms.compute_normal_per_vertex()
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()

        target_hole_diameter = args.tsdf_voxel * 5
        ms.meshing_close_holes(
            maxholesize=int((3.14 * target_hole_diameter) / args.tsdf_voxel)
        )
        ms.compute_normal_per_vertex()

        final_area = ms.get_geometric_measures()["surface_area"] * 10000.0

        # Extract result back to O3D format with colors
        final_m = ms.current_mesh()
        result_mesh = o3d.geometry.TriangleMesh()
        result_mesh.vertices = o3d.utility.Vector3dVector(final_m.vertex_matrix())
        result_mesh.triangles = o3d.utility.Vector3iVector(final_m.face_matrix())
        if final_m.has_vertex_color():
            result_mesh.vertex_colors = o3d.utility.Vector3dVector(
                final_m.vertex_color_matrix()[:, :3]
            )
        result_mesh.compute_vertex_normals()

        # Convert back to trimesh and export
        post_trimesh = open3d_to_trimesh(result_mesh)
        print(
            f"   DEBUG: PyMeshLab post_trimesh has visual: {hasattr(post_trimesh, 'visual')}"
        )
        if hasattr(post_trimesh, "visual") and hasattr(
            post_trimesh.visual, "vertex_colors"
        ):
            print(
                f"   DEBUG: PyMeshLab post_trimesh colors: {post_trimesh.visual.vertex_colors.shape}"
            )
        utils.export_mesh(
            mesh=post_trimesh,
            output_path=os.path.join(args.output_dir, f"{base_name}.obj"),
        )
        export_mesh_glb_fixed(
            mesh=post_trimesh,
            output_path=os.path.join(args.output_dir, f"{base_name}.glb"),
        )

        return raw_area, final_area

    # Process TSDF Volume Mesh
    print("\n>> PyMeshLab Processing: TSDF Volume Mesh")
    tsdf_raw_area, tsdf_final_area = apply_meshlab_pipeline_to_trimesh(
        tsdf_mesh, "04_tsdf_volume_final"
    )

    # Process BPA Mesh
    print("\n>> PyMeshLab Processing: BPA Mesh")
    bpa_raw_area, bpa_final_area = apply_meshlab_pipeline_to_trimesh(
        bpa_mesh, "05_tsdf_bpa_final"
    )

    return tsdf_mesh, (tsdf_raw_area, tsdf_final_area), (bpa_raw_area, bpa_final_area)


def load_depth_image(depth_path, depth_scale=0.001):
    """Load and convert depth image to meters.

    Supports both PNG and RAW (Z16) format.
    RAW format: 16-bit unsigned integer, 1280x720 resolution.
    """
    depth_path = Path(depth_path)

    if depth_path.suffix.lower() == ".raw":
        depth_raw = np.fromfile(depth_path, dtype=np.uint16)
        depth = depth_raw.reshape(720, 1280).astype(np.float32) * depth_scale
        return depth
    else:
        depth_img = Image.open(depth_path)
        depth = np.array(depth_img, dtype=np.float32)

        # Check if the image has 3 channels (e.g., H, W, 3)
        # If true, extract only the first channel to make it (H, W)
        if depth.ndim == 3:
            depth = depth[:, :, 0]

        depth = depth * depth_scale
        return depth


def load_mask_image(mask_path):
    """Load binary mask."""
    mask = np.array(Image.open(mask_path).convert("L"))
    return mask > 127


def create_intrinsics_matrix(fx, fy, cx, cy):
    """Create 3x3 camera intrinsics matrix."""
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def apply_statistical_outlier_removal(
    depth, nb_neighbors=20, std_ratio=2.0, fx=None, fy=None, cx=None, cy=None
):
    """
    Apply statistical outlier removal to depth map using Open3D.
    """
    h, w = depth.shape

    if fx is None:
        fx = fy = w * 0.5
    if cx is None:
        cx = w / 2
    if cy is None:
        cy = h / 2

    points = []
    colors = []

    for v in range(h):
        for u in range(w):
            z = depth[v, u]
            if z > 0:
                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                points.append([x, y, z])
                colors.append([0.5, 0.5, 0.5])

    if len(points) < nb_neighbors:
        return depth

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    cl, ind = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors, std_ratio=std_ratio
    )

    depth_filtered = np.zeros_like(depth)
    inlier_points = np.asarray(pcd.points)[ind]

    for pt in inlier_points:
        x, y, z = pt
        u = int(x * fx / z + cx + 0.5)
        v = int(y * fy / z + cy + 0.5)
        if 0 <= u < w and 0 <= v < h:
            depth_filtered[v, u] = z

    mask_valid = depth > 0
    depth_filtered = np.where(mask_valid & (depth_filtered > 0), depth_filtered, depth)

    return depth_filtered

def save_pointcloud_ply(outdir, pts3d, colors, mask):
    """Save point cloud as PLY."""
    pts = np.concatenate([p[m] for p, m in zip(pts3d, mask)])
    cols = np.concatenate([c[m] for c, m in zip(colors, mask)])

    pcd = trimesh.PointCloud(
        pts.reshape(-1, 3), colors=(cols.reshape(-1, 3) * 255).astype(np.uint8)
    )

    outfile = os.path.join(outdir, "01_raw_pow3r_pointcloud.ply")
    pcd.export(outfile)
    print(f"Exported PLY to {outfile}")
    return outfile

def tsdf_fusion_mesh(
    depths,
    colors,
    intrinsics,
    cam_poses,
    masks=None,
    voxel_length=0.004,
    sdf_trunc=0.02,
    depth_trunc=3.0,
    min_depth=0.01,
    debug=True,
):
    """
    Fuse RGB-D frames into a mesh using TSDF volume integration.

    Args:
        depths: list of depth maps (H, W) in meters
        colors: list of RGB images (H, W, 3) in [0, 1] range
        intrinsics: 3x3 camera intrinsics matrix
        cam_poses: list of 4x4 camera-to-world transformation matrices
        masks: optional list of valid masks (H, W)
        voxel_length: TSDF voxel size in meters
        sdf_trunc: TSDF truncation distance in meters
        depth_trunc: maximum depth to integrate in meters
        min_depth: minimum depth to integrate in meters
        debug: print debug information

    Returns:
        open3d.geometry.TriangleMesh
    """
    print(f"\n>> Running TSDF Fusion...")
    print(
        f"   Voxel size: {voxel_length}m, SDF trunc: {sdf_trunc}m, Depth trunc: {depth_trunc}m"
    )

    height, width = depths[0].shape

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
        width,
        height,
        intrinsics[0, 0],
        intrinsics[1, 1],
        intrinsics[0, 2],
        intrinsics[1, 2],
    )

    for i, (depth, color, pose) in enumerate(zip(depths, colors, cam_poses)):
        depth_img = np.ascontiguousarray((depth * 10000).astype(np.uint16))
        color_img = np.ascontiguousarray((color * 255).astype(np.uint8))
        depth_o3d = o3d.geometry.Image(depth_img)
        color_o3d = o3d.geometry.Image(color_img)

        if masks is not None:
            mask = masks[i]
            depth_masked = depth.copy()
            depth_masked[~mask] = 0
            depth_masked_img = np.ascontiguousarray(
                (depth_masked * 10000).astype(np.uint16)
            )
            depth_o3d = o3d.geometry.Image(depth_masked_img)

            # Expand mask to 3 channels for RGB image
            mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

            # Apply mask to color image (Set background to black)
            color_masked = color.copy()
            color_masked[~mask_3d] = 0
            color_masked_img = np.ascontiguousarray(
                (color_masked * 255).astype(np.uint8)
            )
            color_o3d = o3d.geometry.Image(color_masked_img)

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
            if debug:
                print(f"   Integrated frame {i + 1}/{len(depths)}")
        except Exception as e:
            print(f"   Warning: Failed to integrate frame {i}: {e}")

    # extract the point cloud, mesh, and voxel point cloud
    mesh = volume.extract_triangle_mesh()
    pcd = volume.extract_point_cloud()
    voxel_pcd = volume.extract_voxel_point_cloud()
    mesh.compute_vertex_normals()

    print(f"   Mesh vertices: {len(mesh.vertices)}, triangles: {len(mesh.triangles)}")

    return mesh, pcd, voxel_pcd


def postprocess_mesh(mesh, smooth_iterations=10, keep_largest_clusters_ratio=0.01):
    """
    Post-process mesh: smooth, clean, and remove small disconnected components.

    Args:
        mesh: open3d.geometry.TriangleMesh
        smooth_iterations: number of Taubin smoothing iterations
        keep_largest_clusters_ratio: keep clusters with at least this ratio of total triangles

    Returns:
        cleaned mesh
    """
    print(f"\n>> Post-processing mesh...")
    print(f"   Before: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    print("   Removing duplicates and degenerate triangles...")
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    print(
        f"   After cleanup: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles"
    )

    if smooth_iterations > 0:
        print(f"   Applying Taubin smoothing ({smooth_iterations} iterations)...")
        mesh = mesh.filter_smooth_taubin(number_of_iterations=smooth_iterations)
        mesh.compute_vertex_normals()

    print("   Removing small disconnected components...")
    triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)

    total_triangles = len(mesh.triangles)
    min_triangles = max(100, int(total_triangles * keep_largest_clusters_ratio))

    triangles_to_remove = cluster_n_triangles[triangle_clusters] < min_triangles
    mesh.remove_triangles_by_mask(triangles_to_remove)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    n_clusters_removed = (cluster_n_triangles < min_triangles).sum()
    print(
        f"   Removed {n_clusters_removed} small clusters (threshold: {min_triangles} triangles)"
    )
    print(f"   Final: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    return mesh


def save_tsdf_mesh(outdir, mesh, filename="mesh_tsdf.ply"):
    """Save TSDF mesh to file."""
    outfile = os.path.join(outdir, filename)
    o3d.io.write_triangle_mesh(outfile, mesh)
    print(f"Exported TSDF mesh to {outfile}")
    return outfile


def compute_metric_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre):
    """
    Compute scale factor to recover metric scale from predicted depths.
    Uses median ratio between predicted and known depths.

    Args:
        pred_depths: list of predicted depth maps (H, W)
        known_depths: list of known depth maps (H, W)
        masks: list of valid masks (H, W)
        confs: confidence maps of predicted maps (H, W)
        min_conf_thre: minimum threshold value for the confidence map

    Returns:
        scale_factor: float to multiply point cloud by
    """
    ratios = []
    for pred_d, known_d, mask, conf in zip(pred_depths, known_depths, masks, confs):
        # 1. 將信心分數歸一化到 [0, 1]
        # 使用全圖的最小與最大值進行線性縮放
        c_min, c_max = conf.min(), conf.max()
        if c_max > c_min:
            norm_conf = (conf - c_min) / (c_max - c_min)
        else:
            norm_conf = np.ones_like(conf)  # 若信心圖完全平坦，則預設全為 1

        # 2. 更新有效像素遮罩 (Valid Mask)
        # 條件：原始遮罩 & 雙深度 > 0 & 歸一化信心分數 > 門檻
        valid = (mask > 0) & (pred_d > 0) & (known_d > 0) & (norm_conf > min_conf_thre)

        # 3. 確保有足夠樣本點進行計算
        if valid.sum() > 50:
            ratio = known_d[valid] / pred_d[valid]
            # 使用中位數以排除潛在的離群值 (Outliers)
            median_ratio = np.median(ratio)
            ratios.append(median_ratio)

    if len(ratios) > 0:
        scale_factor = np.median(ratios)
        print(f"  High-conf scale factors per view: {[f'{r:.4f}' for r in ratios]}")
        print(f"  Final Scale Factor (Confidence-weighted): {scale_factor:.4f}")
        return scale_factor
    else:
        print(
            f"  Warning: No high-confidence pixels found (threshold={min_conf_thre}), using 1.0"
        )
        return 1.0
    # ratios = []
    #
    # for pred_d, known_d, mask in zip(pred_depths, known_depths, masks):
    #     valid = mask & (pred_d > 0) & (known_d > 0)
    #
    #     if valid.sum() > 100:
    #         ratio = known_d[valid] / pred_d[valid]
    #         median_ratio = np.median(ratio)
    #         ratios.append(median_ratio)
    #
    # if len(ratios) > 0:
    #     scale_factor = np.median(ratios)
    #     print(f"  Scale factors per view: {[f'{r:.4f}' for r in ratios]}")
    #     print(f"  Scale factors SD: {np.std(ratios):.4f}")
    #     print(f"  Final scale factor: {scale_factor:.4f}")
    #     return scale_factor
    # else:
    #     print("  Warning: Could not compute scale factor, using 1.0")
    #     return 1.0


def run_pow3r_pairwise_inference(slider, pairs, device):
    """
    Run Pow3R inference using AsymmetricSliding.auto_inference_with_info()
    This properly uses known depth and intrinsics.
    """
    results = []

    print(
        f"\n>> Running Pow3R inference on {len(pairs)} pairs with known depth/intrinsics..."
    )

    for view1, view2 in tqdm(pairs):
        view1 = todevice(view1, device)
        view2 = todevice(view2, device)

        if view1["camera_intrinsics"].ndim == 2:
            view1["camera_intrinsics"] = view1["camera_intrinsics"].unsqueeze(0)
        if view2["camera_intrinsics"].ndim == 2:
            view2["camera_intrinsics"] = view2["camera_intrinsics"].unsqueeze(0)

        if view1["depthmap"].ndim == 2:
            view1["depthmap"] = view1["depthmap"].unsqueeze(0)
        if view2["depthmap"].ndim == 2:
            view2["depthmap"] = view2["depthmap"].unsqueeze(0)

        with torch.no_grad():
            pred1, pred2 = slider.auto_inference_with_info(view1, view2)

        results.append({"view1": view1, "view2": view2, "pred1": pred1, "pred2": pred2})
    return results


def collate_inference_results(results, device):
    """Collate pairwise results for global alignment."""
    view1_list = []
    view2_list = []
    pred1_list = []
    pred2_list = []

    for res in results:
        view1_list.append(
            {
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in res["view1"].items()
            }
        )
        view2_list.append(
            {
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in res["view2"].items()
            }
        )
        pred1_list.append(
            {
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in res["pred1"].items()
            }
        )
        pred2_list.append(
            {
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in res["pred2"].items()
            }
        )

    def collate_fn(lst):
        out = {}
        for key in lst[0].keys():
            vals = [d[key] for d in lst]
            if isinstance(vals[0], torch.Tensor):
                out[key] = torch.cat(vals, dim=0)
            elif isinstance(vals[0], list):
                out[key] = sum(vals, [])
            else:
                out[key] = vals
        return out

    view1 = collate_fn(view1_list)
    view2 = collate_fn(view2_list)
    pred1 = collate_fn(pred1_list)
    pred2 = collate_fn(pred2_list)

    return view1, view2, pred1, pred2


def save_combined_depth_comparison(
    known_list, pred_list, output_dir, vmin=0.0, vmax=10.0
):
    """
    Save each view's known and predicted depth as a side-by-side comparison figure.
    """
    # Create the output directory if it doesn't exist
    save_path = os.path.join(output_dir, "pred_and_known_depths")
    os.makedirs(save_path, exist_ok=True)

    num_views = len(known_list)
    print(f"num_views: {num_views}")

    for i in range(num_views):
        # Handle tensor to numpy conversion
        k_depth = (
            known_list[i].detach().cpu().numpy()
            if hasattr(known_list[i], "detach")
            else known_list[i]
        )
        p_depth = (
            pred_list[i].detach().cpu().numpy()
            if hasattr(pred_list[i], "detach")
            else pred_list[i]
        )

        # Squeeze to [H, W] if dimensions are [1, H, W] or [1, 1, H, W]
        k_depth = k_depth.squeeze()
        p_depth = p_depth.squeeze()

        # Create Figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Helper to add colorbar with matching height
        def add_colorbar(im, ax):
            divider = make_axes_locatable(ax)
            # Append an axes to the right, size is 5% of ax, with a pad of 0.1 inch
            cax = divider.append_axes("right", size="5%", pad=0.1)
            plt.colorbar(im, cax=cax)

        # Plot Known Depth
        im0 = axes[0].imshow(k_depth, cmap="jet", vmin=vmin, vmax=vmax)
        axes[0].set_title(f"View {i}: Known Depth")
        axes[0].axis("off")
        add_colorbar(im0, axes[0])

        # Plot Predicted Depth Scale
        im1 = axes[1].imshow(p_depth, cmap="jet", vmin=vmin, vmax=vmax)
        axes[1].set_title(f"View {i}: Pred Depth Scale")
        axes[1].axis("off")
        add_colorbar(im1, axes[1])

        # Save the combined figure
        out_filename = os.path.join(save_path, f"comparison_view_{i:03d}.png")
        plt.tight_layout()
        plt.savefig(out_filename, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved depth comparison for view {i} to {out_filename}")
    return


def save_conf_map(imgs, rgbimg, depths, confs, output_dir):
    n_cols = min(len(imgs), 3)
    n_rows = (len(imgs) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols * 3, figsize=(4 * n_cols * 3, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i in range(len(imgs)):
        row, col = i // n_cols, (i % n_cols) * 3
        axes[row, col].imshow(rgbimg[i])
        axes[row, col].set_title(f"RGB {i}")
        axes[row, col].axis("off")

        axes[row, col + 1].imshow(depths[i], cmap="viridis")
        axes[row, col + 1].set_title(f"Depth {i}")
        axes[row, col + 1].axis("off")

        axes[row, col + 2].imshow(confs[i], cmap="jet")
        axes[row, col + 2].set_title(f"Conf {i}")
        axes[row, col + 2].axis("off")

    for i in range(len(imgs), n_rows * n_cols):
        row, col = i // n_cols, (i % n_cols) * 3
        for j in range(3):
            axes[row, col + j].axis("off")

    plt.tight_layout()
    viz_file = os.path.join(output_dir, "visualization.png")
    plt.savefig(viz_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved visualization to {viz_file}")


if __name__ == "__main__":
    main()
