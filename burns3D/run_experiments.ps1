# Burns3D Experiment Automation Script
# Iterates through wound_D_1 to wound_D_4 with different model configurations

$indices = 1..4
$models = @("dust3r", "mast3r", "pow3r")
$fixed_args = @("--tsdf", "--metric_scale", "--mask_background", "--tsdf_voxel", "0.001", "--statistical", "--bilateral")

foreach ($x in $indices) {
    $input_dir = ".\data\multi_frames\wound_D_$x"
    
    if (-Not (Test-Path $input_dir)) {
        Write-Warning "Directory not found: $input_dir. Skipping..."
        continue
    }

    foreach ($model in $models) {
        if ($model -eq "pow3r") {
            # 1. Pow3R without Coarse-to-Fine
            Write-Host "`n[RECON] Running Pow3R (Single-Pass) on $input_dir..." -ForegroundColor Cyan
            python main.py multi --input_dir $input_dir --model pow3r $fixed_args

            # 2. Pow3R with Coarse-to-Fine
            Write-Host "`n[RECON] Running Pow3R (C2F) on $input_dir..." -ForegroundColor Cyan
            python main.py multi --input_dir $input_dir --model pow3r --use_c2f $fixed_args
        } else {
            # DUSt3R or MASt3R
            Write-Host "`n[RECON] Running $model on $input_dir..." -ForegroundColor Cyan
            python main.py multi --input_dir $input_dir --model $model $fixed_args
        }
    }
}

Write-Host "`n>> All experiments completed!" -ForegroundColor Green
