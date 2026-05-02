import os
from tqdm import tqdm
from common import utils, loader, pre_processing, post_processing as pp
from single_frame import (
    delaunay_triangulation as DT,
    poisson_surface_reconstruction as PSR,
    ball_pivoting_algorithm as BPA,
    best_fit_plane_projection as BFPP,
    digital_planimetry as DP,
)
from common.convert import trimesh_to_open3d, open3d_to_trimesh

def run_single_view_pipeline(args):
    """
    Executes the single-view reconstruction pipeline on a dataset.
    
    Args:
        args: Parsed command line arguments.
    """
    print(f"\n>> Starting Single-View Pipeline on: {args.input_dir}")
    
    # 1. Initialize Loader
    l = loader.Loader()
    rgbs, masks, depths, rgb_paths = l.load_captured_data(
        args.input_dir, 
        depth_scale=args.depth_scale,
        masked_only=args.masked_only
    )
    
    if not rgb_paths:
        print("Error: No valid view data found.")
        return

    # Prepare CSV data for results
    header = [
        "folder",
        "DT_area",
        "PSA_area",
        "BPA_area",
        "BFPP_area",
        "DP_area",
        "DT_time",
        "PSR_time",
        "BPA_time",
        "BFPP_time",
        "DP_time",
    ]
    csv_data = [header]

    # Use directories derived from rgb_paths for saving individual results
    view_dirs = [os.path.dirname(p) for p in rgb_paths]

    # 2. Iterate through each view
    for i in tqdm(range(len(rgb_paths)), desc="Processing views"):
        dirpath = view_dirs[i]
        rgb = rgbs[i]
        mask = masks[i]
        depth = depths[i]
        
        try:
            # 2.1 Pre-processing (Bilateral filtering)
            if args.bilateral:
                depth = pre_processing.bilateral_filter_2d(
                    depth, 
                    d=args.bilateral_d, 
                    sigma_color=args.bilateral_sigma_color, 
                    sigma_space=args.bilateral_sigma_space
                )

            # 2.2 Point cloud extraction and 3D pre-processing
            # Temporarily set loader state to get points for this view
            l.depths = [depth]
            l.rgbs = [rgb]
            l.masks = [mask]
            
            pcd_data = l.get_valid_point_clouds()
            points, colors = pcd_data[0]
            
            if len(points) < 50:
                print(f"Warning: Skipping {dirpath} due to insufficient points.")
                continue

            if args.statistical:
                points, colors = pre_processing.statistical_outliers_filter(
                    points=points, colors=colors, k=args.stat_k, alpha=args.stat_alpha
                )

            # 2.3 Reconstruction Algorithms
            results = {}

            # --- DT ---
            dt_gen = DT.DelaunayTriangulation(points=points, colors=colors)
            mesh_dt, t_dt = dt_gen.generate_mesh()
            mesh_dt = trimesh_to_open3d(mesh_dt)
            mesh_dt = pp.postprocess_mesh(mesh_dt)
            mesh_dt = open3d_to_trimesh(mesh_dt)
            results['DT'] = (mesh_dt, t_dt, utils.compute_surface_area(mesh_dt))

            # --- PSR ---
            psr_gen = PSR.PoissonSurfaceReconstruction(points=points, colors=colors)
            mesh_psr, t_psr = psr_gen.generate_mesh(depth=args.poisson_depth)
            mesh_psr = trimesh_to_open3d(mesh_psr)
            mesh_psr = pp.postprocess_mesh(mesh_psr)
            mesh_psr = open3d_to_trimesh(mesh_psr)
            results['PSR'] = (mesh_psr, t_psr, utils.compute_surface_area(mesh_psr))

            # --- Ball Pivoting ---
            bpa_gen = BPA.BallPivotingAlgorithm(points=points, colors=colors)
            mesh_bpa, t_bpa = bpa_gen.generate_mesh()
            mesh_bpa = trimesh_to_open3d(mesh_bpa)
            mesh_bpa = pp.postprocess_mesh(mesh_bpa)
            mesh_bpa = open3d_to_trimesh(mesh_bpa)
            results['BPA'] = (mesh_bpa, t_bpa, utils.compute_surface_area(mesh_bpa))

            # --- BFPP ---
            mesh_bfpp, area_bfpp,t_bfpp = BFPP.calculate_area_by_2D_projection(
                rgb, depth, l.fx, l.fy, l.cx, l.cy, mask, masked_only=args.masked_only
            )

            # --- DP ---
            area_dp, t_dp = DP.calculate_area_by_pixel_count(
                depth, mask, l.fx, l.fy, masked_only=args.masked_only
            )

            # 2.4 Saving Results
            if args.save_mesh:
                utils.export(results['DT'][0], os.path.join(dirpath, "DT_mesh.obj"))
                utils.export(results['DT'][0], os.path.join(dirpath, "DT_mesh.glb"), fix_for_powerpoint=True)
                utils.export(results['PSR'][0], os.path.join(dirpath, "PSR_mesh.obj"))
                utils.export(results['PSR'][0], os.path.join(dirpath, "PSR_mesh.glb"), fix_for_powerpoint=True)
                utils.export(results['BPA'][0], os.path.join(dirpath, "BPA_mesh.obj"))
                utils.export(results['BPA'][0], os.path.join(dirpath, "BPA_mesh.glb"), fix_for_powerpoint=True)
                utils.export(mesh_bfpp, os.path.join(dirpath, "BFPP.glb"), fix_for_powerpoint=True)

            # Append to CSV
            row = [
                os.path.relpath(dirpath, args.input_dir),
                round(results['DT'][2], 3),
                round(results['PSR'][2], 3),
                round(results['BPA'][2], 3),
                round(area_bfpp, 3),
                round(area_dp, 3),
                round(results['DT'][1], 3),
                round(results['PSR'][1], 3),
                round(results['BPA'][1], 3),
                round(t_bfpp, 3),
                round(t_dp, 3),
            ]
            csv_data.append(row)

        except Exception as e:
            print(f"Error processing {dirpath}: {e}")

    # 3. Export Summary CSV
    result_csv = os.path.join(args.input_dir, "results.csv")
    utils.export_csv(result_csv, csv_data)
    print(f"\n>> Pipeline finished. Summary saved to {result_csv}")
