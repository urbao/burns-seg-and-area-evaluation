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
    import time

    start_time = time.time()
    print(f"\n>> Starting Multi-View Pipeline on: {args.input_dir}")
    print(f"   Model: {args.model}, Resolution: {args.resolution}")

    # 0. Generate Unique Output Directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Construct run name based on impactful arguments
    run_name = f"{timestamp}_{args.model}"
    if args.model == "pow3r" and not getattr(args, "use_c2f", False):
        run_name += "_noc2f"

    if getattr(args, "metric_scale", False):
        run_name += f"_{args.metric_method}_{args.scaling_mode}"
    else:
        run_name += "_unscaled"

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
        use_c2f = getattr(args, "use_c2f", False)
        scene = pow3r_wrapper.run_pow3r_inference_with_data(
            imgs, device=args.device, use_c2f=use_c2f, min_conf_thr=1.0
        )
    elif args.model == "dust3r":
        scene = dust3r_wrapper.run_dust3r_inference(
            rgb_paths, device=args.device, resolution=args.resolution, min_conf_thr=1.0
        )
    elif args.model == "mast3r":
        scene = mast3r_wrapper.run_mast3r_inference(
            rgb_paths, device=args.device, resolution=args.resolution, min_conf_thr=1.0
        )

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

    # Extract raw confidence maps (no normalization to preserve statistical MLE scaling)
    confs = np.array(to_numpy([c for c in scene.im_conf]))

    # Export Visualizations & Point Cloud
    # Export raw point cloud
    utils.save_pointcloud_ply(output_dir, pts3d, rgbimg, msk, filename="raw_scene.ply")

    # Export raw reconstructed scene with cameras
    utils.export_reconstructed_scene(
        output_dir,
        rgbimg,
        pts3d,
        msk,
        focals,
        cams2world,
        "raw_scene.glb",
        cam_size=0.05,
    )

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
            if getattr(args, "bilateral", False):
                d = pre_processing.bilateral_filter_2d(d)
            if getattr(args, "statistical", False) and K is not None:
                d = pre_processing.statistical_outliers_filter(
                    depth_map=d, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]
                )

            # Resize to match model output resolution
            if d.shape != (target_h, target_w):
                d = cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            if m is not None and m.shape != (target_h, target_w):
                # Ensure bool -> uint8 -> resize -> bool
                m_u8 = cv2.resize(
                    m.astype(np.uint8),
                    (target_w, target_h),
                    interpolation=cv2.INTER_NEAREST,
                )
                m = m_u8 > 0

            known_depths.append(d)
            valid_masks.append(m if m is not None else np.ones_like(d, dtype=bool))

    # 4. Scale Recovery
    if args.metric_scale and known_depths:
        method = getattr(args, "metric_method", "median")
        scaling_mode = getattr(args, "scaling_mode", "global")
        print(f"\n>> Recovering metric scale using method: {method} ({scaling_mode})")

        try:
            recovery_func = metric_recovery.get_recovery_method(method)
            # Pass scaling_mode to the recovery function
            metric_scale_factor = recovery_func(
                pred_depths_raw,
                known_depths,
                valid_masks,
                confs,
                args.min_conf_thr,
                scaling_mode=scaling_mode,
            )

            # Apply scale factor to extracted data
            # Check if we have both scale and shift (returns a tuple of (scale, shift) or (scale_list, shift_list))
            if isinstance(metric_scale_factor, tuple):
                s_factor, t_factor = metric_scale_factor
                has_shift = True
            else:
                s_factor = metric_scale_factor
                t_factor = 0.0
                has_shift = False

            if scaling_mode == "per_view":
                print(f"   Applying per-view scale and shift factors...")
                new_pts3d = []
                new_pred_depths = []
                for i in range(len(pts3d)):
                    s = s_factor[i]
                    t = t_factor[i] if has_shift else 0.0
                    p = pts3d[i]
                    d_raw = pred_depths_raw[i]
                    c_i = cams2world[i, :3, 3]

                    # Scale translation
                    cams2world[i, :3, 3] *= s

                    # Apply scale and shift to points along ray direction
                    ray = p - c_i
                    ray_norm = np.linalg.norm(ray, axis=-1, keepdims=True)
                    ray_dir = np.where(ray_norm > 1e-6, ray / ray_norm, 0.0)
                    
                    p_new = s * p + t * ray_dir
                    new_pts3d.append(p_new)

                    # Apply scale and shift to depth map
                    d_new = np.clip(s * d_raw + t, 0.0, None)
                    new_pred_depths.append(d_new)

                pts3d = new_pts3d
                pred_depths = new_pred_depths

                # For reporting/logging, use the median of the per-view factors
                metric_scale_factor_report = float(np.median(s_factor))
                csv_scale_factor = [round(s, 6) for s in s_factor]
                csv_offset = [round(t, 6) for t in t_factor] if has_shift else [0.0] * len(s_factor)
            else:
                # global mode
                s = s_factor
                t = t_factor
                print(f"   Applying global scale factor: {s:.4f}, shift: {t:.4f}")
                
                new_pts3d = []
                new_pred_depths = []
                for i in range(len(pts3d)):
                    p = pts3d[i]
                    d_raw = pred_depths_raw[i]
                    c_i = cams2world[i, :3, 3]

                    # Scale translation
                    cams2world[i, :3, 3] *= s

                    # Apply scale and shift to points along ray direction
                    ray = p - c_i
                    ray_norm = np.linalg.norm(ray, axis=-1, keepdims=True)
                    ray_dir = np.where(ray_norm > 1e-6, ray / ray_norm, 0.0)
                    
                    p_new = s * p + t * ray_dir
                    new_pts3d.append(p_new)

                    # Apply scale and shift to depth map
                    d_new = np.clip(s * d_raw + t, 0.0, None)
                    new_pred_depths.append(d_new)

                pts3d = new_pts3d
                pred_depths = new_pred_depths

                metric_scale_factor_report = float(s)
                csv_scale_factor = round(s, 6)
                csv_offset = round(t, 6)

            # Export Visualizations & Point Cloud
            # Export scaled point cloud
            utils.save_pointcloud_ply(
                output_dir, pts3d, rgbimg, msk, filename="scaled_scene.ply"
            )
            # Export scaled reconstructed scene with cameras
            utils.export_reconstructed_scene(
                output_dir,
                rgbimg,
                pts3d,
                msk,
                focals,
                cams2world,
                "scaled_scene.glb",
                cam_size=0.05,
            )

            # Update the reported scale factor for the CSV
            metric_scale_factor = metric_scale_factor_report

        except Exception as e:
            print(f"   Error during metric scale recovery: {e}")
            import traceback

            traceback.print_exc()
            print("   Proceeding with unscaled reconstruction.")
            pred_depths = pred_depths_raw

    # Calculate evaluation metrics if we have ground-truth sensor depth
    mean_abs_rel = 0.0
    mean_rmse = 0.0
    mean_delta_1 = 0.0
    mean_delta_2 = 0.0
    mean_delta_3 = 0.0

    if known_depths:
        if not pred_depths:
            pred_depths = pred_depths_raw

        from common.evaluation import compute_depth_metrics
        abs_rel_list = []
        rmse_list = []
        delta_1_list = []
        delta_2_list = []
        delta_3_list = []

        for i in range(len(known_depths)):
            metrics = compute_depth_metrics(pred_depths[i], known_depths[i], valid_masks[i])
            abs_rel_list.append(metrics["abs_rel"])
            rmse_list.append(metrics["rmse"])
            delta_1_list.append(metrics["delta_1"])
            delta_2_list.append(metrics["delta_2"])
            delta_3_list.append(metrics["delta_3"])

        mean_abs_rel = float(np.mean(abs_rel_list))
        mean_rmse = float(np.mean(rmse_list))
        mean_delta_1 = float(np.mean(delta_1_list))
        mean_delta_2 = float(np.mean(delta_2_list))
        mean_delta_3 = float(np.mean(delta_3_list))

    # 5. Mesh Reconstruction (TSDF Fusion)
    if args.tsdf:
        print("\n>> Starting Mesh Reconstruction (TSDF Fusion)...")
        # Extract intrinsics for TSDF (scaled to model resolution)
        K_scaled = l.rescale_intrinsics(
            l.get_intrinsics(), l.width, l.height, target_w, target_h
        )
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
            masks=valid_masks if getattr(args, "mask_background", False) else None,
            voxel_length=args.tsdf_voxel,
            sdf_trunc=args.tsdf_voxel * 4,
            depth_trunc=args.tsdf_depth_max,
        )

        # Post-process the TSDF mesh
        print("   Refining TSDF mesh...")
        refined_tsdf_mesh = pp.postprocess_mesh(tsdf_mesh)

        # # BPA Method
        # print("   Reconstructing mesh using BPA...")
        # # Apply statistical outlier removal to point cloud before BPA
        # cl, ind = tsdf_pcd.remove_statistical_outlier(nb_neighbors=150, std_ratio=1.5)
        # filtered_pcd = tsdf_pcd.select_by_index(ind)
        # 
        # bpa_mesh = pp.reconstruct_bpa_mesh(filtered_pcd, args.tsdf_voxel)
        # print("   Refining BPA mesh...")
        # refined_bpa_mesh = pp.postprocess_mesh(bpa_mesh)

        # Export Meshes
        pp.export_mesh_obj_fixed(
            refined_tsdf_mesh, os.path.join(output_dir, "tsdf_volume_final.obj")
        )
        pp.export_mesh_glb_fixed(
            refined_tsdf_mesh, os.path.join(output_dir, "tsdf_volume_final.glb")
        )

        # pp.export_mesh_obj_fixed(
        #     refined_bpa_mesh, os.path.join(output_dir, "tsdf_bpa_final.obj")
        # )
        # pp.export_mesh_glb_fixed(
        #     refined_bpa_mesh, os.path.join(output_dir, "tsdf_bpa_final.glb")
        # )

        # Reporting
        area_tsdf = utils.compute_surface_area(pp.open3d_to_trimesh(refined_tsdf_mesh))

        print("\n" + "=" * 40)
        print("Mesh Surface Area Report (cm^2):")
        print(f"  [TSDF Volume] Final: {area_tsdf:.2f}")
        print("=" * 40)

        # Export Summary CSV
        elapsed_time = time.time() - start_time
        header = [
            "model",
            "metric_method",
            "scaling_mode",
            "scale_factor",
            "offset",
            "TSDF_area",
            "mean_abs_rel",
            "mean_rmse",
            "mean_delta_1",
            "mean_delta_2",
            "mean_delta_3",
            "execution_time",
        ]

        # Format lists to string for CSV cell compatibility
        scale_val = (
            str(csv_scale_factor)
            if isinstance(csv_scale_factor, list)
            else csv_scale_factor
        )
        offset_val = str(csv_offset) if isinstance(csv_offset, list) else csv_offset

        model_name = args.model
        if args.model == "pow3r":
            model_name = (
                "pow3r_c2f" if getattr(args, "use_c2f", False) else "pow3r_no_c2f"
            )

        scaling_mode = getattr(args, "scaling_mode", "global")
        row = [
            model_name,
            getattr(args, "metric_method", "none"),
            scaling_mode,
            scale_val,
            offset_val,
            round(area_tsdf, 3),
            round(mean_abs_rel, 6),
            round(mean_rmse, 6),
            round(mean_delta_1, 6),
            round(mean_delta_2, 6),
            round(mean_delta_3, 6),
            round(elapsed_time, 2),
        ]
        utils.export_csv(os.path.join(output_dir, "results.csv"), [header, row])

    # Save visualizations
    if known_depths:
        # utils.save_combined_depth_comparison(known_depths, pred_depths, output_dir)
        rel_error_pcts = utils.save_conf_map(
            rgbimg,
            pred_depths_raw,
            confs,
            known_depths,
            pred_depths,
            output_dir,
            rgb_paths=rgb_paths,
        )
        from common.evaluation import compute_depth_metrics
        per_view_header = ["view_index", "image_name", "abs_rel", "rmse", "delta_1", "delta_2", "delta_3"]
        per_view_rows = []

        for i in range(len(known_depths)):
            # Convert mask to boolean to filter valid pixels
            is_valid = valid_masks[i] > 0
            if np.any(is_valid):
                # Only average over the valid pixels
                masked_rel_error = np.mean(rel_error_pcts[i][is_valid])
            else:
                masked_rel_error = 0.0
            print(f"Average Relative Error in View {i} (%): {masked_rel_error:.2f}%")

            # Evaluate with standard monocular depth paper metrics
            metrics = compute_depth_metrics(pred_depths[i], known_depths[i], valid_masks[i])
            print(f"  Evaluation Metrics (View {i}):")
            print(f"    Abs Rel: {metrics['abs_rel']:.4f}")
            print(f"    RMSE:    {metrics['rmse']:.4f} m")
            print(f"    delta_1 (d < 1.25):   {metrics['delta_1']:.4f}")
            print(f"    delta_2 (d < 1.25^2): {metrics['delta_2']:.4f}")
            print(f"    delta_3 (d < 1.25^3): {metrics['delta_3']:.4f}")

            # Append to per-view CSV data
            img_name = os.path.basename(rgb_paths[i]) if i < len(rgb_paths) else f"view_{i}"
            per_view_rows.append([
                i,
                img_name,
                round(metrics["abs_rel"], 6),
                round(metrics["rmse"], 6),
                round(metrics["delta_1"], 6),
                round(metrics["delta_2"], 6),
                round(metrics["delta_3"], 6),
            ])

        # Export per-view detailed CSV
        per_view_csv_path = os.path.join(output_dir, "per_view_evaluation.csv")
        utils.export_csv(per_view_csv_path, [per_view_header] + per_view_rows)
        print(f"  Detailed per-view metrics saved to: {per_view_csv_path}")

        print("\n" + "=" * 40)
        print("Overall Evaluation Metrics (Average across all views):")
        print(f"  Abs Rel: {mean_abs_rel:.4f}")
        print(f"  RMSE:    {mean_rmse:.4f} m")
        print(f"  delta_1 (d < 1.25):   {mean_delta_1:.4f}")
        print(f"  delta_2 (d < 1.25^2): {mean_delta_2:.4f}")
        print(f"  delta_3 (d < 1.25^3): {mean_delta_3:.4f}")
        print("=" * 40 + "\n")

    print(f"\n>> Multi-view reconstruction completed. Results in {output_dir}")
