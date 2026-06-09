# Burns3D Batch Experiment Automation Script
#
# This script runs experiments on all subdirectories of a specified root directory.
# For each subfolder, it executes the multi-view reconstruction pipeline for:
#   - DUSt3R
#   - MASt3R
#   - Pow3R (without Coarse-to-Fine / Single-pass)
#   - Pow3R (with Coarse-to-Fine / C2F)
#
# Finally, it aggregates all generated results.csv files into a single Excel (.xlsx) file.
#
# Usage:
#   .\run_batch_experiments.ps1 -RootDir ".\data\multi_frames\sim_wounds"
# Or simply edit the $RootDir default parameter below.

param (
    [string]$RootDir = ".\data\multi_frames\sim_wounds"
)

# Convert relative path to absolute to avoid path issues
$AbsoluteRootDir = Resolve-Path $RootDir
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "Starting batch experiments on subdirectories of:" -ForegroundColor Green
Write-Host "  $AbsoluteRootDir" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Green

# Verify root directory exists
if (-Not (Test-Path $AbsoluteRootDir)) {
    Write-Error "Root directory not found: $AbsoluteRootDir"
    exit 1
}

# Locate all subdirectories in the root folder
$subdirs = Get-ChildItem -Path $AbsoluteRootDir -Directory

if ($subdirs.Count -eq 0) {
    Write-Warning "No subdirectories found in: $AbsoluteRootDir. Nothing to run."
    exit 0
}

Write-Host "Found $($subdirs.Count) subfolders to process." -ForegroundColor Green

# Shared arguments for all runs
$fixed_args = @("--tsdf", "--metric_scale", "--mask_background", "--tsdf_voxel", "0.001", "--statistical", "--bilateral")

$counter = 1
foreach ($subdir in $subdirs) {
    $input_dir = $subdir.FullName
    Write-Host "`n========================================================" -ForegroundColor Magenta
    Write-Host "[$counter / $($subdirs.Count)] Processing folder: $($subdir.Name)" -ForegroundColor Magenta
    Write-Host "Path: $input_dir" -ForegroundColor DarkGray
    Write-Host "========================================================" -ForegroundColor Magenta

    # Models to evaluate (dust3r, mast3r, pow3r with c2f)
    $models = @("dust3r", "mast3r", "pow3r")
    $metricMethods = @(
        "pool_med", "ra_pool_med", 
        "per_img_med", "ra_per_img_med", 
        "global_med", "ra_global_med",
        "lsf", "ra_lsf", "wra_lsf", 
        "lsfs", "ra_lsfs", "wra_lsfs"
    )

    foreach ($model in $models) {
        foreach ($mm in $metricMethods) {
            # Build specific args for each model
            $model_args = @("--model", $model, "--metric_method", $mm, "--scaling_mode", "global")
            if ($model -eq "pow3r") {
                $model_args += "--use_c2f"
            }
            
            Write-Host "`n[RECON] Running $model with $mm (global) on $input_dir..." -ForegroundColor Cyan
            python main.py multi --input_dir $input_dir $model_args $fixed_args
        }
    }

    $counter++
}

Write-Host "`n>> All experiments completed!" -ForegroundColor Green

# Run the results aggregation script
Write-Host "`n[COLLECT] Aggregating results into a single Excel file..." -ForegroundColor Cyan
python collect_results.py --root_dir $AbsoluteRootDir

Write-Host "`n>> Batch run and data collection finished successfully!" -ForegroundColor Green
