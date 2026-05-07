import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add the internal mast3r folder to sys.path
BASE_DIR = Path(__file__).parent.parent / "models" / "mast3r"
sys.path.append(str(BASE_DIR))
# MASt3R depends on DUSt3R
sys.path.append(str(Path(__file__).parent.parent / "models" / "dust3r"))

from mast3r.model import AsymmetricMASt3R
from dust3r.inference import inference as dust3r_inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

def run_mast3r_inference(image_paths, ckpt_path=None, device='cuda', batch_size=1, resolution=512, mode=GlobalAlignerMode.ModularPointCloudOptimizer, min_conf_thr=1.0):
    """
    Run MASt3R inference on a list of image paths.
    Returns the aligned scene object.
    mode: GlobalAlignerMode.PointCloudOptimizer or GlobalAlignerMode.PairViewer
    """
    if ckpt_path is None:
        ckpt_path = str(Path(__file__).parent.parent / "models" / "checkpoints" / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")
    
    # Load model
    model = AsymmetricMASt3R.from_pretrained(ckpt_path).to(device)
    
    # Load images
    images = load_images(image_paths, size=resolution)
    
    # Prepare pairs
    pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
    
    # Inference (MASt3R uses the same inference wrapper as DUSt3R)
    output = dust3r_inference(pairs, model, device, batch_size=batch_size)
    
    # Global Alignment
    scene = global_aligner(output, device=device, mode=mode, min_conf_thr=min_conf_thr)
    
    if mode in [GlobalAlignerMode.PointCloudOptimizer, GlobalAlignerMode.ModularPointCloudOptimizer]:
        print(f"Running global alignment optimization ({mode.value})...")
        scene.compute_global_alignment(init="mst", niter=300, schedule='cosine', lr=0.01)

    import numpy as np
    import open3d as o3d
    import torch

    print("Extracting point cloud data...")
    
    return scene

