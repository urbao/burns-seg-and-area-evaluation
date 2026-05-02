import os
import torch
import numpy as np
from common import utils, loader, pre_processing, post_processing as pp
from multi_frames import pow3r_wrapper, dust3r_wrapper, mast3r_wrapper
from dust3r.utils.image import load_images
from dust3r.cloud_opt import GlobalAlignerMode

def run_multi_view_pipeline(args):
    """
    Executes the multi-view reconstruction pipeline (DUSt3R/MASt3R/Pow3R).
    
    Args:
        args: Parsed command line arguments.
    """
    print(f"\n>> Starting Multi-View Pipeline on: {args.input_dir}")
    print(f"   Model: {args.model}, Resolution: {args.resolution}")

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
        scene = pow3r_wrapper.run_pow3r_inference_with_data(imgs, device=args.device, use_c2f=use_c2f)
    elif args.model == "dust3r":
        scene = dust3r_wrapper.run_dust3r_inference(rgb_paths, device=args.device, resolution=args.resolution)
    elif args.model == "mast3r":
        scene = mast3r_wrapper.run_mast3r_inference(rgb_paths, device=args.device, resolution=args.resolution)

    if scene is None:
        print("Error: Model inference failed.")
        return

    # 3. Scale Recovery (If requested and using sensor data)
    # Note: Pow3R already incorporates sensor data during alignment if provided.
    # For DUSt3R/MASt3R, metric scale recovery would happen here.
    
    # 4. Mesh Reconstruction (TSDF Fusion)
    if args.tsdf:
        # This part requires the TSDF logic from main_final.py refactored into common or multi_frames
        # For now, we point to the possibility of calling it.
        print("\n>> TSDF Fusion and Mesh Post-processing are planned for this section.")
        # tsdf_mesh, tsdf_pcd, voxel_pcd = tsdf_fusion_mesh(...)
        pass

    # 5. Export Results
    output_dir = os.path.join(args.input_dir, "results")
    os.makedirs(output_dir, exist_ok=True)
    
    # Export raw point cloud
    # scene.export_ply(os.path.join(output_dir, "scene.ply"))
    
    print(f"\n>> Multi-view reconstruction completed. Results in {output_dir}")
