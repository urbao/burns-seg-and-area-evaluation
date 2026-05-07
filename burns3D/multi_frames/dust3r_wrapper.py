import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add the internal dust3r folder to sys.path
BASE_DIR = Path(__file__).parent.parent / "models" / "dust3r"
sys.path.append(str(BASE_DIR))

from dust3r.inference import inference as dust3r_inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

def run_dust3r_inference(image_paths, ckpt_path=None, device='cuda', batch_size=1, resolution=512, mode=GlobalAlignerMode.ModularPointCloudOptimizer, min_conf_thr=1.0):
    """
    Run DUSt3R inference on a list of image paths.
    Returns the aligned scene object.
    mode: GlobalAlignerMode.PointCloudOptimizer or GlobalAlignerMode.PairViewer
    """
    if ckpt_path is None:
        ckpt_path = str(Path(__file__).parent.parent / "models" / "checkpoints" / "DUSt3R_ViTLarge_BaseDecoder_512_linear.pth")
    
    # Load model
    model = AsymmetricCroCo3DStereo.from_pretrained(ckpt_path).to(device)
    
    # Load images
    images = load_images(image_paths, size=resolution)
    
    # Prepare pairs
    pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
    
    # Inference
    output = dust3r_inference(pairs, model, device, batch_size=batch_size)
    
    # Global Alignment
    scene = global_aligner(output, device=device, mode=mode, min_conf_thr=min_conf_thr)
    
    # For PointCloudOptimizer and ModularPointCloudOptimizer, we run optimization.
    if mode in [GlobalAlignerMode.PointCloudOptimizer, GlobalAlignerMode.ModularPointCloudOptimizer]:
        print(f"Running global alignment optimization ({mode.value})...")
        scene.compute_global_alignment(init="mst", niter=300, schedule='cosine', lr=0.01)
    
    return scene

