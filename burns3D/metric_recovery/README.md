# Metric Scale Recovery Module

This directory contains different versions of metric scale recovery logic for the multi-view reconstruction pipeline.

## Structure

Each file implements a specific algorithm for recovering the real-world metric scale by comparing predicted depth maps with ground-truth sensor data.

- `median_scaling.py`: Confidence-weighted median ratio.
- `simple_median_scaling.py`: A baseline median ratio calculation using only masks.
- `no_mask_median_scaling.py`: A simple median ratio calculation without using masks or confidence.
- `ransac_scaling.py`: Robust scale estimation using RANSAC to handle outliers.
- `weighted_least_squares_scaling.py`: Statistical optimization weighted by confidence scores.

## Scaling Modes

All recovery methods support two scaling modes:

- `global` (Default): Pools all valid depth pixels from **all views** into a single joint distribution and calculates one single scale factor for the entire scene. This is more robust to views with sparse or noisy sensor data.
- `per_view`: Calculates a specific scale factor for each view independently. If a view has insufficient data, it falls back to the median factor calculated from other valid views.

## How to Add a New Version

1.  **Create a new file**: Add a Python file (e.g., `my_new_scaling.py`).
2.  **Implement the function**: Define a function with the following signature:
    ```python
    def compute_my_new_scale_factor(pred_depths, known_depths, masks, confs, min_conf_thre, scaling_mode="global"):
        # Your logic here
        # Return a single float for "global" mode
        # Return a list of floats for "per_view" mode
        return scale_factor
    ```
3.  **Register it**: Open `__init__.py` and add your new method to the `RECOVERY_METHODS` dictionary.
    ```python
    from .my_new_scaling import compute_my_new_scale_factor

    RECOVERY_METHODS = {
        ...
        "my_new_method": compute_my_new_scale_factor,
    }
    ```
4.  **Use it**: Run the pipeline with the new method:
    ```bash
    python main.py multi --input_dir ... --metric_scale --metric_method my_new_method --scaling_mode global
    ```

## Parameters

- `pred_depths`: List of 2D numpy arrays (predicted depth from the model).
- `known_depths`: List of 2D numpy arrays (ground-truth sensor depth).
- `masks`: List of 2D boolean masks (valid areas).
- `confs`: List of 2D numpy arrays (confidence maps from the model).
- `min_conf_thre`: Float threshold for filtering low-confidence pixels.
- `scaling_mode`: "global" or "per_view".
