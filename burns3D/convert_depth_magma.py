import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse


def convert_depth_to_magma(folder_path, file_name, depth_scale=0.0001):
    folder_path = Path(folder_path)
    target_path = folder_path / file_name
    meta_path = folder_path / "metaData.json"
    output_path = folder_path / "depth_magma.png"

    if not target_path.exists():
        print(f"Error: {target_path} not found.")
        return

    # Load metadata for resolution (primarily needed for .raw files)
    width, height = 1280, 720  # Fallback defaults
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
        width = meta["FrameInfo"]["ResolutionX"]
        height = meta["FrameInfo"]["ResolutionY"]
    else:
        if target_path.suffix == ".raw":
            print(f"Warning: metaData.json not found, using default {width}x{height} for .raw file.")

    # Load depth data based on file extension
    if target_path.suffix == ".raw":
        depth_raw = np.fromfile(target_path, dtype=np.uint16)
        try:
            depth = depth_raw.reshape((height, width)).astype(np.float32) * depth_scale
        except ValueError as e:
            print(f"Error reshaping depth data in {folder_path}: {e}")
            return
    elif target_path.suffix == ".png":
        # Read 16-bit or 8-bit depth PNG without changing its bit depth
        depth_png = cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED)
        if depth_png is None:
            print(f"Error: Failed to load image {target_path}")
            return
        depth = depth_png.astype(np.float32) * depth_scale
    else:
        print(f"Unsupported file format: {target_path.suffix}")
        return

    # Filter out zero values (invalid)
    valid_mask = depth > 0
    if not np.any(valid_mask):
        print(f"Warning: No valid depth data found in {target_path}.")
        return

    # Use fixed limits for visualization: 0.07m to 0.50m (Optimized for RealSense D405)
    d_min, d_max = 0.07, 0.50

    # Clip depth to range and normalize
    depth_clipped = np.clip(depth, d_min, d_max)
    depth_norm = (depth_clipped - d_min) / (d_max - d_min)

    # Apply magma_r colormap
    colormap = plt.get_cmap("magma_r")
    depth_colored = colormap(depth_norm)  # Returns RGBA [0, 1]

    # Convert to 8-bit BGR for OpenCV saving
    depth_colored_bgr = (depth_colored[:, :, :3] * 255).astype(np.uint8)
    depth_colored_bgr = cv2.cvtColor(depth_colored_bgr, cv2.COLOR_RGB2BGR)

    # Set invalid pixels (original zero values) to black
    depth_colored_bgr[~valid_mask] = 0

    cv2.imwrite(str(output_path), depth_colored_bgr)
    print(f"Successfully saved magma_r depth visualization to: {output_path}")


def process_recursive(root_dir, depth_scale):
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"Error: Root directory {root_dir} does not exist.")
        return

    print(f"Scanning directory: {root_path} recursively...")

    # Find all 'depth.raw' or 'depth.png' files recursively
    target_files = []
    for ext in ["depth.raw", "depth_img.png"]:
        target_files.extend(list(root_path.rglob(ext)))

    if not target_files:
        print("No 'depth.raw' or 'depth.png' files found in the specified path.")
        return

    print(f"Found {len(target_files)} depth file(s) to process.\n" + "-" * 50)

    # Process each folder containing the target depth file
    for file_path in target_files:
        target_folder = file_path.parent
        file_name = file_path.name
        convert_depth_to_magma(target_folder, file_name, depth_scale=depth_scale)


if __name__ == "__main__":
    # Configure argparse for command line execution
    parser = argparse.ArgumentParser(description="Recursively convert depth.raw or depth.png files to magma_r visualization.")

    parser.add_argument("--root_dir", type=str, required=True, help="The root directory to search for depth.raw/depth.png files recursively.")
    parser.add_argument("--depth_scale", type=float, default=0.0001, help="Depth scale factor to convert raw depth values to meters. Default is 0.0001.")

    args = parser.parse_args()

    # Execute the recursive processing pipeline
    process_recursive(args.root_dir, args.depth_scale)
