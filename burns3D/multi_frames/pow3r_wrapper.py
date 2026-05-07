import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add the internal pow3r folder to sys.path
BASE_DIR = Path(__file__).parent.parent / "models" / "pow3r"
sys.path.append(str(BASE_DIR))
# Pow3R depends on DUSt3R
sys.path.append(str(Path(__file__).parent.parent / "models" / "dust3r"))

from pow3r.model import inference as pow3r_supr
from dust3r.utils.device import todevice, to_numpy, collate_with_cat
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

def run_pow3r_pairwise_inference(slider, pairs, device, use_c2f=True):
    """
    Run Pow3R inference on all pairs in the scene graph.
    """
    results = []
    for i, (view1, view2) in enumerate(pairs):
        mode_str = "C2F" if use_c2f else "Single-Pass"
        print(f"  [Pow3R] Processing pair {i+1}/{len(pairs)} ({mode_str}): {view1['instance']} <-> {view2['instance']}")
        with torch.no_grad():
            v1, v2 = todevice([view1, view2], device)
            
            if use_c2f:
                # High-detail Coarse-to-Fine inference (Sliding Window)
                pred1, pred2 = slider(v1, v2)
            else:
                # Standard single-pass inference (Same as main_final.py)
                pred1, pred2 = slider.auto_inference_with_info(v1, v2)
                
            # Store results as CPU to save VRAM
            results.append({
                'view1': todevice(v1, 'cpu'),
                'view2': todevice(v2, 'cpu'),
                'pred1': todevice(pred1, 'cpu'),
                'pred2': todevice(pred2, 'cpu')
            })
    return results

def run_pow3r_inference_with_data(imgs, ckpt_path=None, device='cuda', 
                                 mode=GlobalAlignerMode.ModularPointCloudOptimizer, 
                                 use_c2f=True, min_conf_thr=1.0):
    """
    Run Pow3R inference on pre-loaded and decorated image dictionaries.
    """
    if len(imgs) < 2:
        raise ValueError("Pow3R inference requires at least 2 images.")

    if ckpt_path is None:
        ckpt_path = str(Path(__file__).parent.parent / "models" / "checkpoints" / "Pow3R_ViTLarge_BaseDecoder_512_linear.pth")
    
    # Load model
    print(f"Loading Pow3R model from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    
    crop_res = (384, 512)
    slider = pow3r_supr.AsymmetricSliding(crop_res, bootstrap_depth='c2f_both', fix_rays='full', sparsify_depth=1.1)
    slider.load_from_checkpoint(ckpt)
    slider = slider.to(device)
    
    # Generate pairs
    scene_graph = "complete" if len(imgs) <= 10 else "swin-3"
    pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True)
    
    # Run pairwise inference
    results = run_pow3r_pairwise_inference(slider, pairs, device, use_c2f=use_c2f)
    
    # Collate results for the global aligner
    output = collate_with_cat(results)
    
    # Global Alignment
    scene = global_aligner(output, device=device, mode=mode, min_conf_thr=min_conf_thr)
    
    if mode in [GlobalAlignerMode.PointCloudOptimizer, GlobalAlignerMode.ModularPointCloudOptimizer]:
        # Enforce known intrinsics if available
        known_K = [img.get('camera_intrinsics') for img in imgs]
        if all(K is not None for K in known_K):
            print("  [Pow3R] Enforcing known intrinsics in global aligner...")
            # Ensure they are [3,3] tensors on the correct device
            formatted_K = []
            for K in known_K:
                if isinstance(K, np.ndarray):
                    K = torch.from_numpy(K)
                # Keep on CPU for preset_intrinsics as it uses numpy operations
                K = K.cpu().float()
                if K.ndim == 3: K = K.squeeze(0)
                formatted_K.append(K)
            scene.preset_intrinsics(formatted_K)

        print(f"Running global alignment optimization ({mode.value})...")
        scene.compute_global_alignment(init="mst", niter=300, schedule='cosine', lr=0.01)
    
    return scene


