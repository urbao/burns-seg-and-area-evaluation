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

    # 1. DUSt3R
    Write-Host "`n[RECON] Running DUSt3R on $input_dir..." -ForegroundColor Cyan
    python main.py multi --input_dir $input_dir --model dust3r $fixed_args

    # 2. MASt3R
    Write-Host "`n[RECON] Running MASt3R on $input_dir..." -ForegroundColor Cyan
    python main.py multi --input_dir $input_dir --model mast3r $fixed_args

    # 3. Pow3R without Coarse-to-Fine
    Write-Host "`n[RECON] Running Pow3R (Single-Pass) on $input_dir..." -ForegroundColor Cyan
    python main.py multi --input_dir $input_dir --model pow3r $fixed_args

    # 4. Pow3R with Coarse-to-Fine — run all metric_method × scaling_mode combos
    $metricMethods = @("median", "no_mask_median", "simple_median", "ransac", "weighted_least_squares", "linear_regression")
    $scalingModes = @("global", "per_view")
    foreach ($mm in $metricMethods) {
        foreach ($sm in $scalingModes) {
            Write-Host "`n[RECON] Running Pow3R (C2F) with $mm / $sm on $input_dir..." -ForegroundColor Cyan
            python main.py multi --input_dir $input_dir --model pow3r --use_c2f --metric_method $mm --scaling_mode $sm $fixed_args
        }
    }

    $counter++
}

Write-Host "`n>> All experiments completed!" -ForegroundColor Green

# Run the results aggregation script
Write-Host "`n[COLLECT] Aggregating results into a single Excel file..." -ForegroundColor Cyan
python collect_results.py --root_dir $AbsoluteRootDir

Write-Host "`n>> Batch run and data collection finished successfully!" -ForegroundColor Green
