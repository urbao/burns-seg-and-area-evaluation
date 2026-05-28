import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

# Add model directories to sys.path for top-level imports
ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR / "models" / "dust3r"))
sys.path.append(str(ROOT_DIR / "models" / "mast3r"))
sys.path.append(str(ROOT_DIR / "models" / "pow3r"))

from common import utils, loader, pre_processing, post_processing as pp
from multi_frames import pow3r_wrapper, dust3r_wrapper, mast3r_wrapper
import metric_recovery
from dust3r.utils.image import load_images
from dust3r.utils.device import to_numpy
from dust3r.cloud_opt import GlobalAlignerMode

def run_multi_view_pipeline(args):
    """
    Executes the multi-view reconstruction pipeline (DUSt3R/MASt3R/Pow3R).
    
    Args:
        args: Parsed command line arguments.
    """
    print(f"\n>> Starting Multi-View Pipeline on: {args.input_dir}")
    print(f"   Model: {args.model}, Resolution: {args.resolution}")

    # 0. Generate Unique Output Directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Construct run name based on impactful arguments
    run_name = f"{timestamp}_{args.model}"
    if args.model == "pow3r":
        run_name += "_c2f" if getattr(args, 'use_c2f', False) else "_noc2f"
    
    if getattr(args, 'metric_scale', False):
        run_name += f"_{args.metric_method}_{args.scaling_mode}"
    else:
        run_name += "_unscaled"
        
    run_name += f"_thr{args.min_conf_thr}"
    
    if getattr(args, 'tsdf', False):
        run_name += f"_vox{args.tsdf_voxel}"
        
    output_dir = os.path.join(args.input_dir, "results", run_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"   Output Directory: {output_dir}")

    # 1. Initialize Loader
    l = loader.Loader()
    _, _, _, rgb_paths = l.load_captured_data(args.input_dir)
    
    if not rgb_paths:
        print("Error: No images found!")
        return

    # 2. Model Inference
    scene = None
    if args.model == "pow3r":
        # Pow3R requires pre-loaded image dictionaries decorated with sensor data
        imgs = load_images(rgb_paths, size=args.resolution)
        imgs = l.load_auxiliary_data(imgs)
        # Passing use_c2f flag from CLI args
        use_c2f = getattr(args, 'use_c2f', False)
        scene = pow3r_wrapper.run_pow3r_inference_with_data(imgs, device=args.device, use_c2f=use_c2f, min_conf_thr=1.0)
    elif args.model == "dust3r":
        scene = dust3r_wrapper.run_dust3r_inference(rgb_paths, device=args.device, resolution=args.resolution, min_conf_thr=1.0)
    elif args.model == "mast3r":
        scene = mast3r_wrapper.run_mast3r_inference(rgb_paths, device=args.device, resolution=args.resolution, min_conf_thr=1.0)

    if scene is None:
        print("Error: Model inference failed.")
        return

    # Extract raw data from scene
    rgbimg = to_numpy(scene.imgs)
    pts3d = to_numpy(scene.get_pts3d())
    msk = to_numpy(scene.get_masks())
    pred_depths_raw = to_numpy(scene.get_depthmaps())
    
    # Get focal lengths and poses for export
    focals = scene.get_focals().cpu().detach().numpy()
    cams2world = scene.get_im_poses().cpu().detach().numpy()
    
    # Extract and normalize confidence maps to [0, 1]
    raw_confs = to_numpy([c for c in scene.im_conf])
    confs = []
    for c in raw_confs:
        c_min, c_max = c.min(), c.max()
        norm_c = (c - c_min) / (c_max - c_min) if c_max > c_min else np.ones_like(c)
        confs.append(norm_c)
    confs = np.array(confs)
    
    # Export Visualizations & Point Cloud
    # Export raw point cloud
    utils.save_pointcloud_ply(output_dir, pts3d, rgbimg, msk, filename="raw_scene.ply")
    
    # Export raw reconstructed scene with cameras
    utils.export_reconstructed_scene(output_dir, rgbimg, pts3d, msk, focals, cams2world, 'raw_scene.glb', cam_size=0.05)
    
    # Get model output dimensions (Always needed for sensor data resizing and TSDF)
    target_h, target_w = pred_depths_raw[0].shape
    
    # Initialize variables for optional steps
    known_depths = []
    pred_depths = []
    valid_masks = []
    refined_tsdf_mesh = None
    refined_bpa_mesh = None
    metric_scale_factor = 1.0
    csv_scale_factor = 1.0
    csv_offset = 0.0

    # 3. Prepare Sensor Data (Needed for Scaling, TSDF masking, or Viz)
    if l.depths:
        print("\n>> Preparing sensor data (filtering and resizing)...")
        K = l.get_intrinsics()
        for d, m in zip(l.depths, l.masks):
            # Pre-processing (Filters)
            if getattr(args, 'bilateral', False):
                d = pre_processing.bilateral_filter_2d(d)
            if getattr(args, 'statistical', False) and K is not None:
                d = pre_processing.statistical_outliers_filter(
                    depth_map=d, fx=K[0,0], fy=K[1,1], cx=K[0,2], cy=K[1,2]
                )

            # Resize to match model output resolution
            if d.shape != (target_h, target_w):
                d = cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            if m is not None and m.shape != (target_h, target_w):
                # Ensure bool -> uint8 -> resize -> bool
                m_u8 = cv2.resize(m.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                m = m_u8 > 0
            
            known_depths.append(d)
            valid_masks.append(m if m is not None else np.ones_like(d, dtype=bool))

    # 4. Scale Recovery
    if args.metric_scale and known_depths:
        method = getattr(args, 'metric_method', 'median')
        scaling_mode = getattr(args, 'scaling_mode', 'global')
        print(f"\n>> Recovering metric scale using method: {method} ({scaling_mode})")
        
        try:
            recovery_func = metric_recovery.get_recovery_method(method)
            # Pass scaling_mode to the recovery function
            metric_scale_factor = recovery_func(pred_depths_raw, known_depths, valid_masks, confs, args.min_conf_thr, scaling_mode=scaling_mode)
            
            # Apply scale factor to extracted data
            if method == "linear_regression":
                if scaling_mode == "per_view":
                    alphas, betas = metric_scale_factor
                    print(f"   Applying per-view linear regression scale factors and offsets...")
                    new_pts3d = []
                    new_pred_depths = []
                    for i in range(len(pts3d)):
                        alpha = alphas[i]
                        beta = betas[i]
                        p = pts3d[i]
                        d_raw = pred_depths_raw[i]
                        c_i = cams2world[i, :3, 3]
                        
                        ray = p - c_i
                        ray_norm = np.linalg.norm(ray, axis=-1, keepdims=True)
                        ray_dir = np.where(ray_norm > 1e-6, ray / ray_norm, 0.0)
                        
                        # Apply scale to position + offset along ray direction
                        p_new = alpha * p + beta * ray_dir
                        
                        new_pts3d.append(p_new)
                        
                        # Apply to depth map
                        d_new = np.clip(alpha * d_raw + beta, 0.0, None)
                        new_pred_depths.append(d_new)
                        
                        # Scale only translation
                        cams2world[i, :3, 3] *= alpha
                    
                    pts3d = new_pts3d
                    pred_depths = new_pred_depths
                    # For reporting/logging, use the median of the per-view scale factors
                    metric_scale_factor_report = float(np.median(alphas))
                    
                    csv_scale_factor = [round(a, 6) for a in alphas]
                    csv_offset = [round(b, 6) for b in betas]
                else:
                    alpha, beta = metric_scale_factor
                    print(f"   Applying global linear regression scale factor: {alpha:.4f}, offset: {beta:.4f}")
                    new_pts3d = []
                    new_pred_depths = []
                    for i in range(len(pts3d)):
                        p = pts3d[i]
                        d_raw = pred_depths_raw[i]
                        c_i = cams2world[i, :3, 3]
                        
                        ray = p - c_i
                        ray_norm = np.linalg.norm(ray, axis=-1, keepdims=True)
                        ray_dir = np.where(ray_norm > 1e-6, ray / ray_norm, 0.0)
                        
                        p_new = alpha * p + beta * ray_dir
                        new_pts3d.append(p_new)
                        
                        d_new = np.clip(alpha * d_raw + beta, 0.0, None)
                        new_pred_depths.append(d_new)
                    metric_scale_factor_report = float(alpha)
                    
                    csv_scale_factor = round(alpha, 6)
                    csv_offset = round(beta, 6)
            else:
                if scaling_mode == "per_view":
                    print(f"   Applying per-view scale factors...")
                    # metric_scale_factor is a list here
                    pts3d = [p * s for p, s in zip(pts3d, metric_scale_factor)]
                    pred_depths = [p * s for p, s in zip(pred_depths_raw, metric_scale_factor)]
                    for i in range(len(cams2world)):
                        cams2world[i, :3, 3] *= metric_scale_factor[i]
                    
                    # For reporting/logging, use the median of the per-view factors
                    metric_scale_factor_report = float(np.median(metric_scale_factor))
                    
                    csv_scale_factor = [round(s, 6) for s in metric_scale_factor]
                    csv_offset = [0.0] * len(metric_scale_factor)
                else:
                    # global mode: metric_scale_factor is a float
                    if metric_scale_factor != 1.0:
                        print(f"   Applying global scale factor: {metric_scale_factor:.4f}")
                        pts3d = [p * metric_scale_factor for p in pts3d]
                        pred_depths = [p * metric_scale_factor for p in pred_depths_raw]
                        cams2world[:, :3, 3] *= metric_scale_factor
                    else:
                        pred_depths = pred_depths_raw
                    metric_scale_factor_report = float(metric_scale_factor)
                    
                    csv_scale_factor = round(metric_scale_factor, 6)
                    csv_offset = 0.0

            # Export Visualizations & Point Cloud
            # Export scaled point cloud
            utils.save_pointcloud_ply(output_dir, pts3d, rgbimg, msk, filename='scaled_scene.ply')
            # Export scaled reconstructed scene with cameras
            utils.export_reconstructed_scene(output_dir, rgbimg, pts3d, msk, focals, cams2world, 'scaled_scene.glb', cam_size=0.05)
            
            # Update the reported scale factor for the CSV
            metric_scale_factor = metric_scale_factor_report

        except Exception as e:
            print(f"   Error during metric scale recovery: {e}")
            import traceback
            traceback.print_exc()
            print("   Proceeding with unscaled reconstruction.")
            pred_depths = pred_depths_raw

    # 5. Mesh Reconstruction (TSDF Fusion)
    if args.tsdf:
        print("\n>> Starting Mesh Reconstruction (TSDF Fusion)...")
        # Extract intrinsics for TSDF (scaled to model resolution)
        K_scaled = l.rescale_intrinsics(l.get_intrinsics(), l.width, l.height, target_w, target_h)
        print("↓↓↓ Original K ↓↓↓")
        for row in l.get_intrinsics():
            print("[ " + "  ".join(f"{v:8.3f}" for v in row) + " ]")
        print("↓↓↓ Rescaled K ↓↓↓")
        for row in K_scaled:
            print("[ " + "  ".join(f"{v:8.3f}" for v in row) + " ]")
        # Fuse frames into TSDF volume
        tsdf_mesh, tsdf_pcd = pp.tsdf_fusion_mesh(
            depths=pred_depths,
            colors=rgbimg,
            intrinsics=K_scaled,
            cam_poses=cams2world,
            masks=valid_masks if getattr(args, 'mask_background', False) else None,
            voxel_length=args.tsdf_voxel,
            sdf_trunc=args.tsdf_voxel * 4,
            depth_trunc=args.tsdf_depth_max
        )
        
        # Post-process the TSDF mesh
        print("   Refining TSDF mesh...")
        refined_tsdf_mesh = pp.postprocess_mesh(tsdf_mesh)
        
        # BPA Method
        print("   Reconstructing mesh using BPA...")
        # Apply statistical outlier removal to point cloud before BPA
        cl, ind = tsdf_pcd.remove_statistical_outlier(nb_neighbors=150, std_ratio=1.5)
        filtered_pcd = tsdf_pcd.select_by_index(ind)
        
        bpa_mesh = pp.reconstruct_bpa_mesh(filtered_pcd, args.tsdf_voxel)
        print("   Refining BPA mesh...")
        refined_bpa_mesh = pp.postprocess_mesh(bpa_mesh)

        # Export Meshes
        pp.export_mesh_obj_fixed(refined_tsdf_mesh, os.path.join(output_dir, "tsdf_volume_final.obj"))
        pp.export_mesh_glb_fixed(refined_tsdf_mesh, os.path.join(output_dir, "tsdf_volume_final.glb"))
        
        pp.export_mesh_obj_fixed(refined_bpa_mesh, os.path.join(output_dir, "tsdf_bpa_final.obj"))
        pp.export_mesh_glb_fixed(refined_bpa_mesh, os.path.join(output_dir, "tsdf_bpa_final.glb"))

        # Reporting
        area_tsdf = utils.compute_surface_area(pp.open3d_to_trimesh(refined_tsdf_mesh))
        area_bpa = utils.compute_surface_area(pp.open3d_to_trimesh(refined_bpa_mesh))
        
        print("\n" + "=" * 40)
        print("Mesh Surface Area Report (cm^2):")
        print(f"  [TSDF Volume] Final: {area_tsdf:.2f}")
        print(f"  [BPA Method]  Final: {area_bpa:.2f}")
        print("=" * 40)

        # Export Summary CSV
        header = ["model", "metric_method", "scale_factor", "offset", "TSDF_area", "BPA_area"]
        
        # Format lists to string for CSV cell compatibility
        scale_val = str(csv_scale_factor) if isinstance(csv_scale_factor, list) else csv_scale_factor
        offset_val = str(csv_offset) if isinstance(csv_offset, list) else csv_offset
        
        row = [args.model, getattr(args, 'metric_method', 'none'), scale_val, offset_val, round(area_tsdf, 3), round(area_bpa, 3)]
        utils.export_csv(os.path.join(output_dir, "results.csv"), [header, row])

    # Save visualizations
    if known_depths:
        # utils.save_combined_depth_comparison(known_depths, pred_depths, output_dir)
        rel_error_pcts = utils.save_conf_map(rgbimg, pred_depths_raw, confs, known_depths, pred_depths, output_dir, rgb_paths=rgb_paths)
        for i in range(len(rel_error_pcts)):
            # Convert mask to boolean to filter valid pixels
            is_valid = valid_masks[i] > 0
            if np.any(is_valid):
                # Only average over the valid pixels
                masked_rel_error = np.mean(rel_error_pcts[i][is_valid])
            else:
                masked_rel_error = 0.0
            print(f"Average Relative Error in View {i} (%): {masked_rel_error:.2f}%")
    
    print(f"\n>> Multi-view reconstruction completed. Results in {output_dir}")
