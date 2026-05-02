# Burn Segmentation and Area Evaluation

This repository contains a collection of projects for segmenting burn wounds from images and evaluating their surface area. The project is divided into the following main components:

- **`burns_binary_segmentation`**: Binary segmentation of burn wounds (burn vs. non-burn).
- **`burns_multiclass_segmentation`**: Multi-class segmentation of burn wounds by degree.
- **`burns3D`**: Integrated 3D reconstruction and area evaluation pipeline (supersedes `burns_small_area_evaluation` and `burns_large_area_evaluation`).
- **`simluated_wound_size_by_pixels`**: Area estimation using digital planimetry for simulated wounds.

---

## `burns_binary_segmentation`

This component focuses on the binary segmentation of burn wounds, distinguishing between burned and non-burned skin.

### Key Features:

- **Dataset**: A combined dataset from two Roboflow Universe datasets, with annotations manually verified by a physician from NCKU Hospital.
- **Models**: The project experiments with various deep learning models for segmentation, including:
  - ResNet34-UNet (v0.0-v0.7)
  - ResNet50-UNet (v0.8)
  - EfficientNet-b0-UNet (v0.9)
  - EfficientNet-b1-UNet (v0.10)
  - InceptionV4-UNet (v0.11)
- **Training**: The notebooks explore different loss functions (Dice, Focal, Tversky, Lovasz) and training techniques like Automatic Mixed-Precision (AMP) to optimize performance and reduce training time.
- **Inference**: A notebook is provided to load trained models and evaluate their performance on the test set.

---

## `burns_multiclass_segmentation`

This component extends the segmentation task to multiple classes, aiming to classify burn wounds by their degree (e.g., first, second, third degree).

### Key Features:

- **Dataset**: A dataset with degree-specific annotations, created by combining multiple open datasets.
- **Data Cleaning**: The project includes a rigorous data cleaning process to improve annotation accuracy. This involves:
  - Splitting the dataset into two subsets (A and B).
  - Training a model on set A to make predictions on set B, and vice-versa.
  - Filtering out data with low IoU and Dice coefficients, indicating potential mislabeling.
  - The filtered data is then combined to create a cleaner, more reliable dataset.
- **Models**: The project experiments with different models for multi-class segmentation, including:
  - ResNet34-UNet
  - ResNet50-UNet
  - ResNet101-UNet
  - ResNet34-UNet++
- **Inference**: Notebooks are provided for running inference on the test set and for the NCKUH dataset.

---

## `burns3D`

This integrated component supersedes the previously separate `burns_small_area_evaluation` and `burns_large_area_evaluation` folders. It provides a unified pipeline for 3D reconstruction and area evaluation using both single-view and multi-view approaches.

### Key Features:

- **Integrated Pipeline**: Supports both `multi_view` and `single_view` pipelines for comprehensive burn area evaluation.
- **Advanced Models**: Includes inference pipelines for state-of-the-art 3D reconstruction models:
  - **DUSt3R**: Dense Uncalibrated Stereo Reconstruction.
  - **MASt3R**: Multi-Aspect Stereo Reconstruction.
- **Model Comparison**: Enables easy comparison between different reconstruction models and methodologies within a single framework.
- **3D Reconstruction & Fusion**: Combines TSDF fusion, point cloud registration, and various surface reconstruction algorithms (Ball Pivoting, Poisson, etc.) for high-fidelity 3D models.

---

## `simluated_wound_size_by_pixels`

This tool is used to estimate the area of irregular-shaped simulated wounds using the digital planimetry method.

### Key Features:

- **Digital Planimetry**: Estimates wound size by calculating pixel counts in the region of interest (ROI).
- **Size Markers**: Utilizes known size markers within the images to calibrate the pixel-to-area conversion.
- **Irregular Shapes**: Specifically designed to handle the complex geometry of simulated burn wounds.
- **Validation**: Includes scripts and data for validating the accuracy of the area estimation against known regular shapes.

---

## Installation: Open3D with CUDA Support (Windows)

Standard `pip install open3d` on Windows does not support CUDA. To enable GPU acceleration (required for `burns3D` TSDF fusion), Open3D must be built from source or installed via a custom-built wheel.

### Prerequisites

* **OS**: Windows 10/11 (x64)
* **GPU**: NVIDIA GPU with CUDA support (e.g., RTX 30xx/40xx)
* **CUDA Toolkit**: v11.8 (Recommended for compatibility)
* **Python**: 3.8 - 3.11 (Ensure version matches the build environment)

---

### Option 1: Quick Install (Using Pre-built Wheel)

If you have already compiled Open3D and saved the `.whl` file, you can install it directly without rebuilding.</br>
*p.s. The pre-built wheel file is provided in the repo, and it's built in the following setup:* </br>
> - Windows 11 OS
> - RTX 4060 GPU Laptop
> - Python=3.10 created using `conda`
> - Visual Studio 2019
> - CUDA Toolkit 11.8 from https://developer.nvidia.com/cuda-11-8-0-download-archive
> - Git installed
> - CMake=3.26.4 from https://github.com/Kitware/CMake/releases/tag/v3.26.4
> - retrieve the Open3D repo from https://github.com/isl-org/Open3D

1.  **Install CUDA Toolkit 11.8**: Ensure the CUDA runtime is installed on the target machine.
2.  **Install Python**: Use the same version used during compilation (e.g., Python 3.10).
3.  **Install via Pip**:
    ```bash
    # Uninstall existing cpu-only version if present
    pip uninstall open3d -y

    # Install the custom GPU wheel
    pip install path/to/your_saved_wheel/open3d-0.19.0-cp310-cp310-win_amd64.whl
    ```
4.  **Verify Installation**:
    ```python
    import open3d as o3d
    print(o3d.core.cuda.is_available())  # Should return True
    ```

---

### Option 2: Build from Source (The Hard Way)

If you need to re-compile Open3D (e.g., for a new Python version or GPU architecture), follow these steps strictly to avoid common Windows build errors.

#### 1. Build Tools Requirements
* **CUDA Toolkit**: Suggest to install v11.8
* **Visual Studio 2019 (VS16)**: Must install the `"Desktop development with C++"` workload.
* **CMake**: v3.26 or higher.
* **Git**: Ensure it is installed.

#### 2. Clone Repository
Do not download the ZIP. Use git with recursive submodules.</br>
*Official Tutorial:* https://www.open3d.org/docs/latest/compilation.html#compilation-unix-python
```bash
# clone the Open3D repo from official GitHub page
git clone --recursive [https://github.com/isl-org/Open3D](https://github.com/isl-org/Open3D)
cd Open3D
mkdir build
cd build
```
```bash
# Use this to generate the build the project from source code
# update the CUDA number based on your CUDA architecture
# make sure te utf-8 is set, so the later install process will not have Chinese char issue
cmake -G "Visual Studio 16 2019" -A x64 ^
      -DBUILD_CUDA_MODULE=ON ^
      -DCUDA_ARCHITECTURES=89 ^
      -DBUILD_PYTHON_MODULE=ON ^
      -DPYTHON_EXECUTABLE="您的Python路徑" ^
      -DCMAKE_INSTALL_PREFIX="C:\Open3D_Install" ^
      -DCMAKE_CXX_FLAGS="/utf-8" ^
      -DCMAKE_C_FLAGS="/utf-8" ^
      -DCMAKE_BUILD_TYPE=Release ^
      ..
```
```bash
# install the Open3D and the pybind to enable pip version Open3D
# highly recommend to set the parellel param based on your PC's capability because the installation time is long
cmake --build . --config Release --target install --parallel 14
```

#### After the installation is completed, go and check if the `./Open3D/build/lib/python_package/pip_package/XXXX.whl` wheel file is existed. If yes, then run the `pip install XXXX.whl` to install the CUDA supported Pip version Open3D.
