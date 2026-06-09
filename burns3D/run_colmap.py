import os
import sys
import shutil
import subprocess
import argparse
from pathlib import Path


def find_colmap_binary():
    """
    Search for colmap executable in colmap-x64-windows-cuda directory or system PATH.
    """
    possible_paths = [
        # Check standard Windows zip package structure
        "./colmap-x64-windows-cuda/colmap.bat",
        "./colmap-x64-windows-cuda/colmap.exe",
        "./colmap-x64-windows-cuda/bin/colmap.exe",
        "./colmap/colmap.bat",
        "./colmap/colmap.exe",
        "./colmap/bin/colmap.exe",
    ]

    for p in possible_paths:
        abs_p = os.path.abspath(p)
        if os.path.exists(abs_p):
            return abs_p

    # Fallback to system path
    colmap_in_path = shutil.which("colmap")
    if colmap_in_path:
        return colmap_in_path

    # Check for shutil whoami fallback (Windows usually doesn't have whoish)
    try:
        subprocess.run(["colmap", "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=(os.name == "nt"))
        return "colmap"
    except Exception:
        pass

    return None


def run_command(cmd, log_file=None):
    """
    Run shell command and return stdout/stderr, saving to log_file if provided.
    """
    try:
        use_shell = os.name == 'nt'
        # If logging, open file, else capture
        if log_file:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n--- Executing command: {' '.join(cmd)} ---\n")
                f.flush()
                res = subprocess.run(cmd, stdout=f, stderr=f, text=True, check=True, shell=use_shell)
            return True, ""
        else:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, shell=use_shell)
            return True, res.stdout
    except subprocess.CalledProcessError as e:
        err_msg = f"Command failed: {' '.join(cmd)}\nError code: {e.returncode}\nStderr: {e.stderr if hasattr(e, 'stderr') else ''}"
        if log_file:
            try:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"\n[ERROR] {err_msg}\n")
            except Exception:
                pass
        return False, err_msg
    except Exception as e:
        err_msg = f"Failed to execute command: {e}"
        return False, err_msg


def process_wound_folder(wound_dir, colmap_bin, use_gpu, force_overwrite, extract_gpu_flag, matching_gpu_flag):
    """
    Runs COLMAP reconstruction on a single wound folder.
    """
    wound_name = os.path.basename(wound_dir)
    print(f"\n==================================================")
    print(f"Processing Wound: {wound_name}")
    print(f"==================================================")

    # 1. Gather view directories (subfolders with datetime names containing color.png)
    view_dirs = []
    for entry in os.scandir(wound_dir):
        if entry.is_dir() and entry.name != "colmap" and entry.name != "results":
            color_img_path = os.path.join(entry.path, "color.png")
            if os.path.exists(color_img_path):
                view_dirs.append(entry.path)

    if len(view_dirs) < 2:
        print(f"[SKIP] Insufficient views found in {wound_name} (found {len(view_dirs)} views, need at least 2).")
        return False, "Less than 2 views"

    print(f"Found {len(view_dirs)} views to reconstruct.")

    # 2. Setup COLMAP Workspace
    colmap_workspace = os.path.join(wound_dir, "colmap")
    images_dir = os.path.join(colmap_workspace, "images")
    db_path = os.path.join(colmap_workspace, "database.db")
    sparse_dir = os.path.join(colmap_workspace, "sparse")
    log_path = os.path.join(colmap_workspace, "colmap_run.log")

    if force_overwrite and os.path.exists(colmap_workspace):
        shutil.rmtree(colmap_workspace)

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(sparse_dir, exist_ok=True)

    # Copy color images into colmap images folder, renaming with unique folder names
    print("Preparing image set...")
    for vdir in view_dirs:
        vname = os.path.basename(vdir)
        src = os.path.join(vdir, "color.png")
        dst = os.path.join(images_dir, f"{vname}.png")
        shutil.copy2(src, dst)

    # Clean existing database if any
    if os.path.exists(db_path):
        os.remove(db_path)

    # 3. COLMAP Steps
    # Step 3.1: Feature Extraction
    print("Step 1/4: Feature Extraction...")
    extract_cmd = [
        colmap_bin, "feature_extractor",
        "--database_path", db_path,
        "--image_path", images_dir,
        "--ImageReader.camera_model", "PINHOLE",
        extract_gpu_flag, "1" if use_gpu else "0"
    ]
    ok, err = run_command(extract_cmd, log_path)
    if not ok:
        print(f"[FAIL] Feature extraction failed for {wound_name}. Check log: {log_path}")
        return False, f"Feature extraction failed: {err}"

    # Step 3.2: Exhaustive Feature Matching
    print("Step 2/4: Feature Matching...")
    matching_cmd = [
        colmap_bin, "exhaustive_matcher",
        "--database_path", db_path,
        matching_gpu_flag, "1" if use_gpu else "0"
    ]
    ok, err = run_command(matching_cmd, log_path)
    if not ok:
        print(f"[FAIL] Feature matching failed for {wound_name}. Check log: {log_path}")
        return False, f"Feature matching failed: {err}"

    # Step 3.3: Reconstruction Mapping
    print("Step 3/4: Sparse Reconstruction Mapper...")
    mapper_cmd = [
        colmap_bin, "mapper",
        "--database_path", db_path,
        "--image_path", images_dir,
        "--output_path", sparse_dir,
        "--Mapper.min_model_size", "2",
        "--Mapper.tri_ignore_two_view_tracks", "0",
        "--Mapper.init_min_num_inliers", "30",
        "--Mapper.init_min_tri_angle", "4",
        "--Mapper.init_max_error", "8",
        "--Mapper.filter_max_reproj_error", "8"
    ]
    ok, err = run_command(mapper_cmd, log_path)
    if not ok:
        print(f"[FAIL] Sparse mapper failed for {wound_name}. Check log: {log_path}")
        return False, f"Mapper failed: {err}"

    # Check if a model was successfully generated (should create a folder named '0' in sparse)
    model_dir = os.path.join(sparse_dir, "0")
    if not os.path.exists(model_dir):
        msg = "Mapping ran but failed to reconstruct. 2-3 views might have insufficient feature overlaps/matches."
        print(f"[FAIL] {msg}")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n[RECONSTRUCTION FAILURE] {msg}\n")
        return False, "Mapping failed to register views"

    # Step 3.4: Export / Convert model to TXT and PLY
    print("Step 4/7: Exporting Reconstruction Model formats...")
    # Convert to PLY
    ply_path = os.path.join(sparse_dir, "reconstruction.ply")
    ply_cmd = [
        colmap_bin, "model_converter",
        "--input_path", model_dir,
        "--output_path", ply_path,
        "--output_type", "PLY"
    ]
    run_command(ply_cmd, log_path)

    # Convert to TXT
    txt_dir = os.path.join(sparse_dir, "txt")
    os.makedirs(txt_dir, exist_ok=True)
    txt_cmd = [
        colmap_bin, "model_converter",
        "--input_path", model_dir,
        "--output_path", txt_dir,
        "--output_type", "TXT"
    ]
    run_command(txt_cmd, log_path)

    # Step 3.5: Dense Reconstruction
    print("Step 5/7: Image Undistorter (Dense Prep)...")
    dense_dir = os.path.join(colmap_workspace, "dense")
    os.makedirs(dense_dir, exist_ok=True)
    undistort_cmd = [
        colmap_bin, "image_undistorter",
        "--image_path", images_dir,
        "--input_path", model_dir,
        "--output_path", dense_dir,
        "--output_type", "COLMAP"
    ]
    ok, err = run_command(undistort_cmd, log_path)
    if not ok:
        print(f"[FAIL] Image undistorter failed for {wound_name}. Check log: {log_path}")
        return True, "Sparse success, dense prep failed"

    if use_gpu:
        print("Step 6/7: PatchMatch Stereo (Dense Depth estimation)...")
        pm_cmd = [
            colmap_bin, "patch_match_stereo",
            "--workspace_path", dense_dir,
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.geom_consistency", "true"
        ]
        ok, err = run_command(pm_cmd, log_path)
        if not ok:
            print(f"[FAIL] PatchMatch stereo failed for {wound_name}. Check log: {log_path}")
            return True, "Sparse success, PatchMatch failed"

        print("Step 7/7: Stereo Fusion (Dense Point Cloud creation)...")
        fused_ply_path = os.path.join(dense_dir, "fused.ply")
        fusion_cmd = [
            colmap_bin, "stereo_fusion",
            "--workspace_path", dense_dir,
            "--workspace_format", "COLMAP",
            "--input_type", "geometric",
            "--output_path", fused_ply_path
        ]
        ok, err = run_command(fusion_cmd, log_path)
        if not ok:
            print(f"[FAIL] Stereo fusion failed for {wound_name}. Check log: {log_path}")
            return True, "Sparse success, Stereo fusion failed"

        print(f"[SUCCESS] Wound {wound_name} reconstructed successfully (Sparse & Dense)!")
        print(f"          Sparse model output saved in: {sparse_dir}")
        print(f"          Dense model output saved in: {dense_dir}")
        print(f"          Fused PLY model visualization saved to: {fused_ply_path}")
    else:
        print("[INFO] Skipping PatchMatch Stereo and Stereo Fusion because GPU mode is disabled (CPU mode).")
        print(f"[SUCCESS] Wound {wound_name} reconstructed successfully (Sparse only)!")
        print(f"          Sparse model output saved in: {sparse_dir}")
        print(f"          PLY model visualization saved to: {ply_path}")

    return True, "Success"


def check_gpu_parameter_name(colmap_bin):
    """
    Check if the COLMAP version uses SiftExtraction or FeatureExtraction parameter name for GPU.
    """
    try:
        use_shell = os.name == 'nt'
        res = subprocess.run([colmap_bin, "feature_extractor", "-h"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=use_shell)
        help_text = res.stdout + res.stderr
        if "FeatureExtraction.use_gpu" in help_text:
            return "--FeatureExtraction.use_gpu"
        if "SiftExtraction.use_gpu" in help_text:
            return "--SiftExtraction.use_gpu"
        return "--FeatureExtraction.use_gpu"
    except Exception:
        return "--FeatureExtraction.use_gpu"


def check_matching_gpu_parameter_name(colmap_bin):
    """
    Check if the COLMAP version uses SiftMatching or FeatureMatching parameter name for GPU.
    """
    try:
        use_shell = os.name == 'nt'
        res = subprocess.run([colmap_bin, "exhaustive_matcher", "-h"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=use_shell)
        help_text = res.stdout + res.stderr
        if "FeatureMatching.use_gpu" in help_text:
            return "--FeatureMatching.use_gpu"
        if "SiftMatching.use_gpu" in help_text:
            return "--SiftMatching.use_gpu"
        return "--FeatureMatching.use_gpu"
    except Exception:
        return "--FeatureMatching.use_gpu"


def main():
    parser = argparse.ArgumentParser(
        description="Run COLMAP sparse reconstruction on all multi-view wound capture directories."
    )
    parser.add_argument(
        "--input_root",
        type=str,
        default="./data/multi_frames/sim_wounds",
        help="Root directory containing wound folders",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution (disable GPU SIFT extraction/matching).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Clear old COLMAP runs and rerun from scratch.",
    )
    args = parser.parse_args()

    # Find COLMAP binary
    colmap_bin = find_colmap_binary()
    if not colmap_bin:
        print("Error: Could not locate COLMAP executable.")
        print("Please ensure colmap-x64-windows-cuda folder is present in the current folder,")
        print("or that 'colmap' is available in your system's PATH.")
        sys.exit(1)

    print(f"Using COLMAP executable: {colmap_bin}")
    use_gpu = not args.cpu
    print(f"GPU Mode: {'ENABLED' if use_gpu else 'DISABLED (CPU Mode)'}")

    # Detect GPU option names based on COLMAP version help output
    extract_gpu_flag = check_gpu_parameter_name(colmap_bin)
    matching_gpu_flag = check_matching_gpu_parameter_name(colmap_bin)
    print(f"Detected extraction GPU option: {extract_gpu_flag}")
    print(f"Detected matching GPU option: {matching_gpu_flag}")

    # Validate input root directory
    input_root = os.path.abspath(args.input_root)
    if not os.path.exists(input_root):
        print(f"Error: Input root directory '{args.input_root}' does not exist.")
        sys.exit(1)

    # Locate wound subdirectories
    wound_dirs = []
    for entry in sorted(os.scandir(input_root), key=lambda e: e.name):
        if entry.is_dir():
            wound_dirs.append(entry.path)

    if not wound_dirs:
        print(f"No wound folders found in: {input_root}")
        sys.exit(0)

    print(f"Found {len(wound_dirs)} wound directories to process.")

    results_summary = []

    # Process each wound folder
    for wdir in wound_dirs:
        wname = os.path.basename(wdir)
        try:
            success, reason = process_wound_folder(wdir, colmap_bin, use_gpu, args.force, extract_gpu_flag, matching_gpu_flag)
            results_summary.append((wname, "SUCCESS" if success else "FAILED", reason))
        except Exception as e:
            print(f"[ERROR] Exception processing {wname}: {e}")
            results_summary.append((wname, "ERROR", str(e)))

    # Print Final Summary Report
    print("\n" + "=" * 55)
    print("COLMAP RUN SUMMARY REPORT")
    print("=" * 55)
    print(f"{'Wound Folder':<25} | {'Status':<10} | {'Details'}")
    print("-" * 55)
    
    success_count = 0
    fail_count = 0
    skip_count = 0

    for wname, status, reason in results_summary:
        print(f"{wname:<25} | {status:<10} | {reason}")
        if status == "SUCCESS":
            success_count += 1
        elif "Less than 2 views" in reason:
            skip_count += 1
        else:
            fail_count += 1

    print("-" * 55)
    print(f"Processed: {len(results_summary)} | Success: {success_count} | Failed: {fail_count} | Skipped: {skip_count}")
    print("=" * 55)


if __name__ == "__main__":
    main()
