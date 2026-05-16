import argparse
import sys
import warnings

# Mute PyTorch deprecation warnings to keep the console clean
warnings.filterwarnings("ignore", category=FutureWarning)

def setup_cli():
    parser = argparse.ArgumentParser(description="Burns3D: 3D Reconstruction Pipeline for Burn Wound Assessment")
    subparsers = parser.add_subparsers(dest="command", help="Pipeline to execute")

    # --- Single View Sub-command ---
    single_parser = subparsers.add_parser("single", help="Run single-view reconstruction pipeline (batch)")
    single_parser.add_argument("--input_dir", type=str, required=True, help="Directory containing capture folders")
    single_parser.add_argument("--depth_scale", type=float, default=0.0001, help="Scale to convert raw depth to meters")
    single_parser.add_argument("--masked_only", action="store_true", default=True, help="Only process masked wound area")
    single_parser.add_argument("--save_mesh", action="store_true", default=True, help="Save reconstructed meshes to disk")
    
    # Pre-processing flags
    single_parser.add_argument("--bilateral", action="store_true", default=True, help="Apply bilateral filtering to depth maps")
    single_parser.add_argument("--bilateral_d", type=int, default=10)
    single_parser.add_argument("--bilateral_sigma_color", type=float, default=0.005)
    single_parser.add_argument("--bilateral_sigma_space", type=int, default=10)
    
    single_parser.add_argument("--statistical", action="store_true", default=True, help="Apply statistical outlier removal")
    single_parser.add_argument("--stat_k", type=int, default=50)
    single_parser.add_argument("--stat_alpha", type=float, default=1.5)
    
    # Algorithm parameters
    single_parser.add_argument("--poisson_depth", type=int, default=9, help="Depth for Poisson reconstruction")

    # --- Multi View Sub-command ---
    multi_parser = subparsers.add_parser("multi", help="Run multi-view reconstruction pipeline (DUSt3R/MASt3R/Pow3R)")
    multi_parser.add_argument("--input_dir", type=str, required=True, help="Directory containing view images and sensor data")
    multi_parser.add_argument("--model", type=str, choices=["dust3r", "mast3r", "pow3r"], default="pow3r")
    multi_parser.add_argument("--resolution", type=int, default=512, help="Image resolution for model inference")
    multi_parser.add_argument("--device", type=str, default="cuda", help="Computation device")
    multi_parser.add_argument("--use_c2f", action="store_true", help="Use Coarse-to-Fine (Sliding Window) inference for Pow3R")
    multi_parser.add_argument("--tsdf", action="store_true", default=True, help="Execute TSDF Fusion mesh reconstruction")
    multi_parser.add_argument("--tsdf_voxel", type=float, default=0.001, help="Voxel size in meters")
    multi_parser.add_argument("--tsdf_depth_max", type=float, default=3.0, help="Maximum depth for TSDF integration")
    multi_parser.add_argument("--metric_scale", action="store_true", default=True, help="Recover real-world scale using sensor data")
    multi_parser.add_argument("--metric_method", type=str, default="median", choices=["median", "no_mask_median", "simple_median", "ransac", "weighted_least_squares"], help="Method for metric scale recovery")
    multi_parser.add_argument("--scaling_mode", type=str, default="whole_scene", choices=["whole_scene", "per_view"], help="Whether to apply a single scale factor to the whole scene or per-view")
    multi_parser.add_argument("--min_conf_thr", type=float, default=0.5, help="Minimum confidence threshold for scale recovery")

    # Multi-view Pre-processing flags
    multi_parser.add_argument("--bilateral", action="store_true", help="Apply bilateral filtering to sensor depth maps")
    multi_parser.add_argument("--statistical", action="store_true", help="Apply statistical outlier removal to sensor depth maps")
    multi_parser.add_argument("--mask_background", action="store_true", help="Use mask for TSDF fusion to generate object-only 3D model")

    return parser.parse_args()

def main():
    args = setup_cli()

    if args.command == "single":
        from pipelines import single_frame_pipeline
        single_frame_pipeline.run_single_view_pipeline(args)
    elif args.command == "multi":
        from pipelines import multi_frames_pipeline
        multi_frames_pipeline.run_multi_view_pipeline(args)
    else:
        print("Error: No command specified. Use 'single' or 'multi'.")
        sys.exit(1)

if __name__ == "__main__":
    main()
